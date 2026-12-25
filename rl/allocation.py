"""Read the allocation written by rl/train.py. The app itself never imports FinRL."""

import json
import os
from datetime import date
from pathlib import Path

DEFAULT_PATH = "models/rl_allocation.json"
MAX_AGE_DAYS = 7


def load_allocation(
    tickers: list, path: str | None = None, today: date | None = None
) -> dict:
    """Return the trained weights, or say why they cannot be used."""
    file = Path(path or os.getenv("RL_ALLOCATION_PATH", DEFAULT_PATH))
    if not file.exists():
        return _unavailable("no trained model; run `python -m rl.train`")
    data = json.loads(file.read_text(encoding="utf-8"))

    missing = sorted(set(tickers) - set(data["tickers"]))
    if missing:
        return _unavailable(f"model was not trained on {', '.join(missing)}")
    age = ((today or date.today()) - date.fromisoformat(data["as_of"])).days
    if age > MAX_AGE_DAYS:
        return _unavailable(f"allocation is {age} days old; retrain")

    return {
        "status": "ok",
        "as_of": data["as_of"],
        "weights": data["weights"],
        "out_of_sample": data["out_of_sample"],
    }


def _unavailable(reason: str) -> dict:
    return {"status": "unavailable", "reason": reason}
