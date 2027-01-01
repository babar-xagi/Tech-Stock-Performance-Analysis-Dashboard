"""Generate static PNG charts from the processed dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_DIR = Path(__file__).resolve().parent
PROCESSED_PATH = DATA_DIR / "processed_tech_stock_data.csv"
PLOT_DIR = DATA_DIR / "static_plots"
CORE_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "TSLA"]


def load_processed() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_PATH, parse_dates=["Date"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    return df


def plot_individual_stock_performance(df: pd.DataFrame, ticker: str) -> None:
    stock = df[df["Ticker"] == ticker]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(f"{ticker} Stock Performance", fontsize=16)

    axes[0].plot(stock["Date"], stock["Close"], color="#2563EB")
    axes[0].plot(stock["Date"], stock["MA50"], color="#F59E0B", label="MA50")
    axes[0].plot(stock["Date"], stock["MA200"], color="#EF4444", label="MA200")
    axes[0].set_title("Close Price")
    axes[0].set_ylabel("Price (USD)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(stock["Date"], stock["Volume"], color="#93C5FD", width=1.0)
    axes[1].set_title("Volume Traded")
    axes[1].set_ylabel("Volume")
    axes[1].set_xlabel("Date")
    axes[1].grid(True, alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(PLOT_DIR / f"{ticker.lower()}_price_volume.png", dpi=140)
    plt.close(fig)


def plot_cumulative_returns(df: pd.DataFrame, tickers: list[str]) -> None:
    plt.figure(figsize=(14, 7))
    for ticker in tickers:
        stock = df[df["Ticker"] == ticker]
        plt.plot(stock["Date"], stock["Cumulative_Return"], label=ticker)
    plt.title("Cumulative Returns of Tech Stocks")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "cumulative_returns.png", dpi=140)
    plt.savefig(DATA_DIR / "cumulative_returns.png", dpi=140)
    plt.close()


def plot_daily_returns_distribution(df: pd.DataFrame, tickers: list[str]) -> None:
    plt.figure(figsize=(14, 7))
    for ticker in tickers:
        stock = df[df["Ticker"] == ticker]
        sns.histplot(stock["Daily_Return"].dropna(), kde=True, label=ticker, alpha=0.45)
    plt.title("Distribution of Daily Returns")
    plt.xlabel("Daily Return")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "daily_returns_distribution.png", dpi=140)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, tickers: list[str]) -> None:
    returns = (
        df[df["Ticker"].isin(tickers)]
        .pivot(index="Date", columns="Ticker", values="Daily_Return")
        .reindex(columns=tickers)
    )
    plt.figure(figsize=(10, 8))
    sns.heatmap(returns.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Matrix of Daily Returns")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "correlation_heatmap.png", dpi=140)
    plt.savefig(DATA_DIR / "correlation_heatmap.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    try:
        processed = load_processed()
    except FileNotFoundError as exc:
        raise SystemExit("processed_tech_stock_data.csv not found. Run preprocess_data.py first.") from exc

    PLOT_DIR.mkdir(exist_ok=True)
    print("Processed data loaded. Shape:", processed.shape)

    print("Generating individual stock performance plots...")
    for ticker in CORE_TICKERS:
        plot_individual_stock_performance(processed, ticker)

    print("Generating cumulative returns plot...")
    plot_cumulative_returns(processed, CORE_TICKERS)

    print("Generating daily returns distribution plot...")
    plot_daily_returns_distribution(processed, CORE_TICKERS)

    print("Generating correlation heatmap...")
    plot_correlation_heatmap(processed, CORE_TICKERS)

    print(f"Static plots saved in {PLOT_DIR} and the project root.")
