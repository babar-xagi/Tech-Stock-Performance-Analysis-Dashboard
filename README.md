# Tech Stock Intelligence Dashboard

Interactive Streamlit app for analyzing technology stocks from 2020 through the latest available trading day.

The project downloads adjusted OHLCV history, builds returns and technical indicators, and serves a multi-tab dashboard with prices, risk, correlation, and comparison views.

## Universe

Core names: `AAPL`, `MSFT`, `AMZN`, `GOOGL`, `NVDA`, `TSLA`

Expanded tech set: `META`, `AMD`, `NFLX`, `AVGO`, `ORCL`, `CRM`, `ADBE`, `INTC`, `QCOM`, `IBM`

Benchmark: `SPY`

## Features

- Overview cards, normalized performance, and return ranking
- Candlesticks with MA20 / MA50 / MA200 and volume
- Cumulative returns, daily-return distributions, and monthly heatmaps
- Rolling volatility, drawdowns, correlation, and risk/return scatter
- RSI, MACD, and Bollinger Bands
- Comparison table with CAGR, Sharpe, Sortino, max drawdown, VaR, win rate, and beta vs SPY
- Filterable data explorer with CSV export
- Optional in-app refresh from Yahoo Finance

## Run locally

```bash
pip install -r requirements.txt
python download_data.py
python preprocess_data.py
streamlit run dashboard.py
```

The repository already includes processed CSVs, so the dashboard can start without a fresh download:

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

Optional static charts:

```bash
python visualize_static.py
```

## Project layout

| File | Role |
| --- | --- |
| `download_data.py` | Fetch Yahoo Finance history into `tech_stock_data.csv` |
| `preprocess_data.py` | Clean prices and compute indicators into `processed_tech_stock_data.csv` |
| `dashboard.py` | Streamlit application |
| `charts.py` | Plotly chart builders |
| `visualize_static.py` | Export PNG charts to `static_plots/` |
