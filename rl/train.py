"""Train a PPO portfolio agent with FinRL and test it on later, unseen dates.

Two environments, because FinRL's dependencies cannot fetch current Yahoo data:
    python -m data.market_data --tickers AAPL,MSFT,NVDA     # app environment
    python -m rl.train --prices models/prices.csv           # requirements-rl.txt
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
from finrl.agents.stablebaselines3.models import DRLAgent
from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)

from backtesting.engine import BacktestEngine
from rl.allocation import DEFAULT_PATH

FEATURES = ["close", "high", "low"]
TIME_WINDOW = 30
COMMISSION = 0.001


def to_long(prices: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """yfinance's (field, ticker) columns -> the date/tic rows FinRL expects."""
    frames = []
    for ticker in tickers:
        frame = prices.xs(ticker, level=1, axis=1)[
            ["Open", "High", "Low", "Close", "Volume"]
        ]
        frame = frame.rename(columns=str.lower).rename_axis("date").reset_index()
        frames.append(frame.assign(tic=ticker))
    long = pd.concat(frames).dropna()
    long["date"] = pd.to_datetime(long["date"]).dt.strftime("%Y-%m-%d")
    # Every ticker must have every date.
    complete = long.groupby("date")["tic"].transform("count") == len(tickers)
    return long[complete].sort_values(["date", "tic"]).reset_index(drop=True)


class PortfolioEnv(PortfolioOptimizationEnv):
    """FinRL's environment plus the seed() hook that Stable-Baselines3 expects."""

    def seed(self, seed=None):
        return [seed]


def make_env(frame: pd.DataFrame, workdir: str) -> PortfolioEnv:
    return PortfolioEnv(
        frame.copy(),
        initial_amount=100_000,
        features=FEATURES,
        time_window=TIME_WINDOW,
        comission_fee_pct=COMMISSION,
        normalize_df="by_previous_time",
        cwd=workdir,
    )


def train(
    prices: pd.DataFrame, tickers: list, timesteps: int, test_fraction: float = 0.2
) -> dict:
    tickers = sorted(tickers)
    data = to_long(prices, tickers)
    dates = sorted(data["date"].unique())
    split = int(len(dates) * (1 - test_fraction))
    if split <= TIME_WINDOW or len(dates) - split <= 1:
        raise ValueError(f"Not enough history: {len(dates)} trading days")
    train_frame = data[data["date"] < dates[split]]
    # The test window needs the preceding TIME_WINDOW-1 days as its first observation.
    test_frame = data[data["date"] >= dates[split - TIME_WINDOW + 1]]

    with tempfile.TemporaryDirectory() as workdir:
        train_env, _ = make_env(train_frame, workdir).get_sb_env()
        model = DRLAgent(train_env).get_model(
            "ppo",
            model_kwargs={"n_steps": 256, "batch_size": 64, "learning_rate": 3e-4},
            seed=42,
            verbose=0,
        )
        model = DRLAgent.train_model(
            model, tb_log_name="ppo", total_timesteps=timesteps
        )

        env, observation = make_env(test_frame, workdir).get_sb_env()
        weights, done = {}, [False]
        day = TIME_WINDOW - 1
        test_dates = sorted(test_frame["date"].unique())
        while not done[0]:
            action, _ = model.predict(observation, deterministic=True)
            weights[test_dates[day]] = to_weights(action[0], tickers)
            if day == len(test_dates) - 1:
                break
            observation, _, done, _ = env.step(action)
            day += 1

    return {
        "as_of": dates[-1],
        "tickers": tickers,
        "weights": weights[dates[-1]],
        "out_of_sample": backtest(on_dates(prices, dates), tickers, weights),
        "timesteps": timesteps,
    }


def on_dates(prices: pd.DataFrame, dates: list) -> pd.DataFrame:
    """Keep the days the model saw, so the replay covers the same calendar."""
    return prices[prices.index.strftime("%Y-%m-%d").isin(dates)]


def write_atomic(path: Path, text: str) -> None:
    """Readers see the old file or the new one, never a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def to_weights(action, tickers: list) -> dict:
    """The env's own rule: index 0 is cash; softmax unless already a valid weight vector."""
    total = action.sum()
    if abs(total - 1) > 1e-6 or action.min() < 0:
        action = PortfolioOptimizationEnv._softmax_normalization(None, action)
    return {
        name: round(float(w), 4)
        for name, w in zip(["cash", *tickers], action, strict=True)
    }


def backtest(prices: pd.DataFrame, tickers: list, weights: dict) -> dict:
    """Replay the unseen-date weights through Backtrader, with commission and slippage."""
    frame = pd.DataFrame.from_dict(weights, orient="index")[tickers]
    frame.index = pd.to_datetime(frame.index)
    window = prices[prices.index >= frame.index[0]]
    result = BacktestEngine().run_backtest(window, frame)
    close = window["Close"][tickers]
    result["equal_weight_return_pct"] = float(
        (close.iloc[-1] / close.iloc[0] - 1).mean()
    )
    result["start"], result["end"] = min(weights), max(weights)
    return result


def read_prices(path: str) -> pd.DataFrame:
    """Read the CSV written by data/market_data.py back into (field, ticker) columns."""
    return pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, help="CSV from data.market_data")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--out", default=DEFAULT_PATH)
    args = parser.parse_args()

    prices = read_prices(args.prices)
    result = train(prices, list(prices["Close"].columns), args.timesteps)
    write_atomic(Path(args.out), json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
