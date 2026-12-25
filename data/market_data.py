import yfinance as yf
import pandas as pd
from typing import List, Optional


class MarketDataProvider:
    def __init__(self):
        pass

    def get_historical_data(
        self, tickers: List[str], start_date: str, end_date: str, interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch historical market data using yfinance.
        """
        # Download data for all tickers
        data = yf.download(tickers, start=start_date, end=end_date, interval=interval)
        return data

    def get_current_price(self, ticker: str) -> Optional[float]:
        """
        Fetch the most recent closing price for a single ticker.
        """
        try:
            ticker_obj = yf.Ticker(ticker)
            todays_data = ticker_obj.history(period="1d")
            if not todays_data.empty:
                return float(todays_data["Close"].iloc[0])
        except Exception as e:
            print(f"Error fetching current price for {ticker}: {e}")
        return None


def main() -> None:
    """Save prices to CSV for rl/train.py, which runs in a separate environment."""
    import argparse
    from datetime import date, timedelta
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--tickers", required=True, help="comma separated, at least two"
    )
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--out", default="models/prices.csv")
    args = parser.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",")]
    end = date.today()
    prices = MarketDataProvider().get_historical_data(
        tickers, str(end - timedelta(days=365 * args.years)), str(end)
    )
    if prices.empty or prices["Close"].isna().all().any():
        raise SystemExit("Price download failed; nothing written")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.out)
    print(f"Wrote {len(prices)} trading days to {args.out}")


if __name__ == "__main__":
    main()
