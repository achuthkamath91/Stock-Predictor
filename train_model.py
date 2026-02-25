"""Train a simple regression model on Google stock data."""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error
import joblib

# Constants
DATA_FILE = Path(__file__).parent / "data" / "goog_history.csv"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_FILE = MODEL_DIR / "goog_linear_regression.pkl"


def prepare_features(df: pd.DataFrame, lookback: int = 5) -> (np.ndarray, np.ndarray):
    """Create sliding-window features based on the closing price."""
    closes = df["Close"].values
    X, y = [], []
    for i in range(lookback, len(closes)):
        X.append(closes[i - lookback : i])
        y.append(closes[i])
    return np.array(X), np.array(y)


def main():
    # ensure we have historical data; download automatically if missing
    if not DATA_FILE.exists():
        print(f"Data file not found: {DATA_FILE}. Downloading data now...")
        try:
            # import here to avoid circular issues when running as script
            from data.download_data import download_history
            download_history()
        except Exception as e:
            raise RuntimeError("Failed to download data. Install yfinance and rerun.") from e

    df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
    X, y = prepare_features(df, lookback=5)

    # time-series aware cross-validation to estimate generalization error
    tscv = TimeSeriesSplit(n_splits=5)
    model = LinearRegression()
    scores = cross_val_score(model, X, y, cv=tscv, scoring="neg_mean_squared_error")
    mse_scores = -scores
    print("CV MSE scores:", mse_scores)
    print(f"Mean CV MSE: {mse_scores.mean():.4f}")

    # fit final model on all available data
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)
    print(f"Model trained on full dataset and saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
