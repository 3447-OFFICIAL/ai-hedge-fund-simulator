import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import BacktestEngine
from rl.allocation import load_allocation


def prices(days=200, tickers=("AAA", "BBB")):
    """AAA rises steadily, BBB falls steadily."""
    index = pd.bdate_range("2025-01-01", periods=days)
    columns = {}
    for ticker, drift in zip(tickers, (1.004, 0.996), strict=True):
        close = 100 * drift ** np.arange(days)
        for field, values in (
            ("Open", close),
            ("High", close * 1.01),
            ("Low", close * 0.99),
            ("Close", close),
            ("Volume", np.full(days, 1_000_000)),
        ):
            columns[(field, ticker)] = values
    return pd.DataFrame(columns, index=index)


def write_model(tmp_path, as_of):
    path = tmp_path / "rl.json"
    path.write_text(
        json.dumps(
            {
                "as_of": as_of,
                "tickers": ["AAA", "BBB"],
                "weights": {"cash": 0.2, "AAA": 0.5, "BBB": 0.3},
                "out_of_sample": {},
            }
        )
    )
    return str(path)


def test_allocation_reports_why_it_is_unavailable(tmp_path):
    today = date(2026, 1, 20)
    missing = load_allocation(["AAA"], str(tmp_path / "none.json"), today)
    assert (
        missing["status"] == "unavailable" and "no trained model" in missing["reason"]
    )
    stale = load_allocation(["AAA"], write_model(tmp_path, "2026-01-01"), today)
    assert "19 days old" in stale["reason"]
    unknown = load_allocation(["ZZZ"], write_model(tmp_path, "2026-01-19"), today)
    assert "ZZZ" in unknown["reason"]


def test_fresh_allocation_is_returned(tmp_path):
    result = load_allocation(
        ["AAA"], write_model(tmp_path, "2026-01-19"), date(2026, 1, 20)
    )
    assert result["status"] == "ok"
    assert result["weights"]["AAA"] == 0.5


def test_backtest_follows_dated_weights():
    data = prices(100)
    index = data.index
    hold_winner = pd.DataFrame({"AAA": 0.9, "BBB": 0.0}, index=index)
    switch = hold_winner.copy()
    switch.iloc[50:] = [0.0, 0.9]  # move into the falling stock half way
    winner = BacktestEngine().run_backtest(data, hold_winner)["final_value"]
    switched = BacktestEngine().run_backtest(data, switch)["final_value"]
    assert winner > switched > 0


def test_finrl_training_end_to_end():
    pytest.importorskip("finrl", reason="needs the requirements-rl.txt environment")
    from rl.train import train

    result = train(prices(), ["BBB", "AAA"], timesteps=256)
    assert result["tickers"] == ["AAA", "BBB"]
    assert result["weights"].keys() == {"cash", "AAA", "BBB"}
    assert sum(result["weights"].values()) == pytest.approx(1, abs=1e-3)
    assert result["out_of_sample"]["start"] > "2025-07-01"  # only unseen dates
    assert result["out_of_sample"]["final_value"] > 0


def test_replay_skips_days_the_model_never_saw():
    pytest.importorskip("finrl", reason="needs the requirements-rl.txt environment")
    from rl.train import train

    data = prices()
    data.loc[data.index[-1], ("Close", "BBB")] = np.nan
    result = train(data, ["AAA", "BBB"], timesteps=256)["out_of_sample"]
    assert result["end"] == data.index[-2].strftime("%Y-%m-%d")
    assert np.isfinite(result["final_value"])
