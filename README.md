# 📈 Tech Stock Intelligence Dashboard

A modern Streamlit app for exploring technology stocks from **2020 through 31 Dec 2026**.  
It downloads adjusted market data, builds returns and technical indicators, and turns them into an interactive dashboard for prices, risk, correlation, and comparison.

![Overview dashboard](screenshots/01_overview.png)

---

## ✨ What this project does

This project is a full analysis workspace for large tech names. You can filter tickers and dates, compare performance, inspect risk, and export the underlying data.

- 📥 Download daily OHLCV history from Yahoo Finance
- 🧹 Clean prices and compute returns, moving averages, volatility, and technicals
- 📊 Explore the market in a dark, multi-tab Streamlit dashboard
- 🖼️ Generate static PNG charts for reports and the README gallery

---

## 🖼️ Screenshots

### 🏠 Overview
KPI cards, snapshot prices, normalized performance, and return ranking.

![Overview cards](screenshots/01_overview.png)

![Normalized performance and ranking](screenshots/02_overview_charts.png)

### 🕯️ Prices & Volume
Candlesticks with MA20 / MA50 / MA200, plus closing-price and volume charts.

![Prices and volume](screenshots/03_prices_volume.png)

### 📉 Returns
Cumulative returns, daily-return distribution, and a monthly return heatmap.

![Returns charts](screenshots/04_returns.png)

![Monthly returns heatmap](screenshots/05_monthly_returns.png)

### ⚠️ Risk & Correlation
Rolling volatility, drawdowns, correlation heatmap, and risk vs return.

![Risk and correlation](screenshots/06_risk_correlation.png)

![Correlation heatmap and risk scatter](screenshots/07_correlation_risk.png)

### 📐 Technicals
Bollinger Bands, RSI, MACD, and a trend signal table.

![Technicals overview](screenshots/08_technicals.png)

![RSI and MACD](screenshots/09_rsi_macd.png)

### 🏆 Comparison
Side-by-side metrics with CAGR, Sharpe, Sortino, drawdown, VaR, win rate, and beta vs SPY.

![Comparison table](screenshots/10_comparison.png)

### 🔎 Data Explorer
Filterable processed rows with CSV download.

![Data explorer](screenshots/11_data_explorer.png)

---

## 🧭 Universe

| Group | Tickers |
| --- | --- |
| ⭐ Core 6 | `AAPL` `MSFT` `AMZN` `GOOGL` `NVDA` `TSLA` |
| 💻 Expanded tech | `META` `AMD` `NFLX` `AVGO` `ORCL` `CRM` `ADBE` `INTC` `QCOM` `IBM` |
| 📌 Benchmark | `SPY` |

---

## 🚀 Features

- 🏠 Overview cards, sparklines, normalized performance, and ranking
- 🕯️ Candlestick charts with moving averages and volume
- 📈 Cumulative returns, return histograms, and monthly heatmaps
- 📊 Volatility, drawdowns, correlation, and risk/return scatter
- 🧪 RSI, MACD, Bollinger Bands, and trend labels
- 📋 Comparison table with CAGR, Sharpe, Sortino, max drawdown, VaR, win rate, and beta
- 📤 CSV export for comparison results and filtered data
- 🔄 Optional in-app refresh from Yahoo Finance

---

## 🛠️ Tech stack

- 🐍 Python
- 🎈 Streamlit
- 🐼 Pandas / NumPy
- 📡 yfinance
- 📉 Plotly
- 🎨 Matplotlib / Seaborn for static charts

---

## ▶️ Run locally

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Optional: refresh the dataset

```bash
python download_data.py
python preprocess_data.py
```

3. Start the dashboard

```bash
streamlit run dashboard.py
```

The repo already includes processed CSVs, so you can launch the app without downloading again.

Optional static charts:

```bash
python visualize_static.py
```

---

## 📁 Project layout

| File | Role |
| --- | --- |
| `download_data.py` | 📥 Fetch Yahoo Finance history into `tech_stock_data.csv` |
| `preprocess_data.py` | 🧹 Clean prices and compute indicators into `processed_tech_stock_data.csv` |
| `dashboard.py` | 🎈 Streamlit application |
| `charts.py` | 📊 Plotly chart builders |
| `visualize_static.py` | 🖼️ Export PNG charts to `static_plots/` |
| `screenshots/` | 📸 Dashboard screenshots used in this README |

---

## 📝 Notes

- Prices are split- and dividend-adjusted.
- Risk stats use the date range selected in the sidebar.
- Dataset currently covers **2 Jan 2020 → 31 Dec 2026**.
