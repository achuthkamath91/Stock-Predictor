"""Utility to download Google stock data using yfinance."""
import yfinance as yf
import pandas as pd
from pathlib import Path

OUTPUT = Path(__file__).parent / "goog_history.csv"


def download_history(symbol: str = "GOOG", period: str = "5y") -> pd.DataFrame:
    """Download historical data for the given symbol and save to CSV."""
    print(f"Downloading {symbol} data ({period})...")
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    df.to_csv(OUTPUT)
    print(f"Saved to {OUTPUT}")
    return df


if __name__ == "__main__":
    download_history()
