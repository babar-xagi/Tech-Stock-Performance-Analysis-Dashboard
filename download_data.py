"""Download historical OHLCV data for the dashboard universe."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent
RAW_PATH = DATA_DIR / "tech_stock_data.csv"

# Original mega-cap set plus a broader tech universe and SPY as a market benchmark.
TICKERS = [
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "NVDA",
    "TSLA",
    "META",
    "AMD",
    "NFLX",
    "AVGO",
    "ORCL",
    "CRM",
    "ADBE",
    "INTC",
    "QCOM",
    "IBM",
    "SPY",
]

START_DATE = "2020-01-01"


def default_end_date() -> str:
    """Yahoo Finance treats the end date as exclusive, so request tomorrow."""
    return (date.today() + timedelta(days=1)).isoformat()


def _flatten_download(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Convert a yfinance MultiIndex frame into a tidy long table."""
    if raw.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"])

    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        # yfinance may return (Price, Ticker) or (Ticker, Price).
        price_first = bool(level0 & {"Open", "High", "Low", "Close", "Adj Close", "Volume"})
        for ticker in tickers:
            try:
                piece = raw.xs(ticker, axis=1, level=1 if price_first else 0).copy()
            except KeyError:
                continue
            piece["Ticker"] = ticker
            frames.append(piece)
    else:
        piece = raw.copy()
        piece["Ticker"] = tickers[0]
        frames.append(piece)

    if not frames:
        return pd.DataFrame(columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"])

    tidy = pd.concat(frames)
    tidy = tidy.reset_index()
    date_col = "Date" if "Date" in tidy.columns else tidy.columns[0]
    tidy = tidy.rename(columns={date_col: "Date"})
    tidy["Date"] = pd.to_datetime(tidy["Date"]).dt.tz_localize(None).dt.normalize()

    if "Close" not in tidy.columns and "Adj Close" in tidy.columns:
        tidy["Close"] = tidy["Adj Close"]

    keep = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
    tidy = tidy[keep].dropna(subset=["Close"])
    tidy = tidy.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return tidy


def download_stock_data(
    tickers: list[str] | None = None,
    start_date: str = START_DATE,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download daily OHLCV history and return a tidy DataFrame."""
    tickers = tickers or TICKERS
    end_date = end_date or default_end_date()
    raw = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    return _flatten_download(raw, tickers)


def save_raw_data(df: pd.DataFrame, path: Path = RAW_PATH) -> Path:
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    end_date = default_end_date()
    print(f"Downloading {len(TICKERS)} tickers from {START_DATE} to {end_date}...")
    stock_data = download_stock_data(TICKERS, START_DATE, end_date)

    if stock_data.empty:
        raise SystemExit("Failed to download data.")

    save_raw_data(stock_data)
    print(f"Saved {len(stock_data):,} rows to {RAW_PATH.name}")
    print(f"Date range: {stock_data['Date'].min().date()} → {stock_data['Date'].max().date()}")
    print("Tickers:", ", ".join(sorted(stock_data["Ticker"].unique())))
    print(stock_data.head())
