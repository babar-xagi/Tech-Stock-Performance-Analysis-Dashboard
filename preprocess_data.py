"""Clean downloaded prices and compute returns, trend, risk, and technicals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RAW_PATH = DATA_DIR / "tech_stock_data.csv"
PROCESSED_PATH = DATA_DIR / "processed_tech_stock_data.csv"


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return macd, signal, hist


def add_indicators(group: pd.DataFrame) -> pd.DataFrame:
    """Add return, trend, volatility, and technical columns for one ticker."""
    df = group.sort_values("Date").copy()
    close = df["Close"]

    df["Daily_Return"] = close.pct_change()
    df["Cumulative_Return"] = (1 + df["Daily_Return"]).cumprod() - 1
    df["MA20"] = close.rolling(20).mean()
    df["MA50"] = close.rolling(50).mean()
    df["MA200"] = close.rolling(200).mean()
    df["Volatility_21"] = df["Daily_Return"].rolling(21).std()
    df["Volume_MA20"] = df["Volume"].rolling(20).mean()
    df["RSI14"] = _rsi(close, 14)
    macd, signal, hist = _macd(close)
    df["MACD"] = macd
    df["MACD_Signal"] = signal
    df["MACD_Hist"] = hist

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["BB_Mid"] = bb_mid
    df["BB_Upper"] = bb_mid + 2 * bb_std
    df["BB_Lower"] = bb_mid - 2 * bb_std

    wealth = (1 + df["Daily_Return"].fillna(0)).cumprod()
    df["Drawdown"] = wealth / wealth.cummax() - 1
    df["Dollar_Volume"] = df["Close"] * df["Volume"]
    return df


def preprocess_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns and compute analytics for every ticker."""
    data = df.copy()
    data.columns = [str(col).strip() for col in data.columns]

    rename_map = {
        "date": "Date",
        "ticker": "Ticker",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Close",
        "volume": "Volume",
    }
    data = data.rename(columns={col: rename_map.get(col.lower(), col) for col in data.columns})

    required = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None).dt.normalize()
    data["Ticker"] = data["Ticker"].astype(str).str.upper()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["Date", "Ticker", "Close"]).sort_values(["Ticker", "Date"])
    frames = [add_indicators(group) for _, group in data.groupby("Ticker", sort=False)]
    processed = pd.concat(frames, ignore_index=True)
    processed = processed.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return processed


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"])


def save_processed(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> Path:
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    try:
        raw = load_raw()
    except FileNotFoundError as exc:
        raise SystemExit("tech_stock_data.csv not found. Run download_data.py first.") from exc

    print("Original data loaded. Shape:", raw.shape)
    processed = preprocess_stock_data(raw)
    if processed.empty:
        raise SystemExit("Failed to preprocess data.")

    save_processed(processed)
    print(f"Saved {len(processed):,} rows to {PROCESSED_PATH.name}")
    print(f"Date range: {processed['Date'].min().date()} → {processed['Date'].max().date()}")
    print("Columns:", ", ".join(processed.columns))
