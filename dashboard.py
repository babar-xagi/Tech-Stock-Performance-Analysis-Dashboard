"""Modern Streamlit dashboard for tech stock performance analysis."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from charts import (
    PALETTE,
    bollinger_chart,
    candlestick_chart,
    correlation_heatmap,
    drawdown_chart,
    line_chart,
    macd_chart,
    monthly_heatmap,
    normalized_performance,
    ranking_bar,
    returns_histogram,
    risk_return_scatter,
    rsi_chart,
    sparkline,
    volatility_chart,
)
from download_data import START_DATE, TICKERS, default_end_date, download_stock_data, save_raw_data
from preprocess_data import PROCESSED_PATH, preprocess_stock_data, save_processed

TRADING_DAYS = 252
BENCHMARK = "SPY"

COMPANY_INFO = {
    "AAPL": {"name": "Apple", "sector": "Consumer Electronics"},
    "MSFT": {"name": "Microsoft", "sector": "Software"},
    "AMZN": {"name": "Amazon", "sector": "E-Commerce / Cloud"},
    "GOOGL": {"name": "Alphabet", "sector": "Internet"},
    "NVDA": {"name": "NVIDIA", "sector": "Semiconductors"},
    "TSLA": {"name": "Tesla", "sector": "EV / Auto"},
    "META": {"name": "Meta", "sector": "Social / Ads"},
    "AMD": {"name": "AMD", "sector": "Semiconductors"},
    "NFLX": {"name": "Netflix", "sector": "Streaming"},
    "AVGO": {"name": "Broadcom", "sector": "Semiconductors"},
    "ORCL": {"name": "Oracle", "sector": "Software / Cloud"},
    "CRM": {"name": "Salesforce", "sector": "Software"},
    "ADBE": {"name": "Adobe", "sector": "Software"},
    "INTC": {"name": "Intel", "sector": "Semiconductors"},
    "QCOM": {"name": "Qualcomm", "sector": "Semiconductors"},
    "IBM": {"name": "IBM", "sector": "IT Services"},
    "SPY": {"name": "S&P 500 ETF", "sector": "Benchmark"},
}

CORE_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "TSLA"]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: Inter, Segoe UI, sans-serif; }
.stApp {
  background:
    radial-gradient(1200px 500px at 10% -10%, rgba(56,189,248,0.16), transparent 50%),
    radial-gradient(900px 400px at 100% 0%, rgba(167,139,250,0.12), transparent 45%),
    #070B14;
}
.block-container { padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1400px; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0C1424 0%, #0A101C 100%);
  border-right: 1px solid rgba(148,163,184,0.12);
}
.hero {
  padding: 1.15rem 1.3rem 1.05rem;
  border: 1px solid rgba(148,163,184,0.14);
  border-radius: 20px;
  background: linear-gradient(135deg, rgba(15,23,42,0.92), rgba(15,23,42,0.62));
  margin-bottom: 1rem;
}
.hero h1 { margin: 0; font-size: 1.85rem; letter-spacing: -0.03em; }
.hero p { margin: 0.35rem 0 0; color: #94A3B8; }
.kpi-note { color: #94A3B8; font-size: 0.85rem; }
div[data-testid="stMetric"] {
  background: rgba(16,24,39,0.88);
  border: 1px solid rgba(148,163,184,0.14);
  border-radius: 16px;
  padding: 0.85rem 0.95rem;
}
div[data-testid="stMetric"] label { color: #94A3B8 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
.stTabs [data-baseweb="tab"] {
  background: rgba(16,24,39,0.7);
  border-radius: 999px;
  padding: 0.45rem 0.95rem;
  border: 1px solid rgba(148,163,184,0.12);
}
.stTabs [aria-selected="true"] {
  background: rgba(56,189,248,0.16) !important;
  border-color: rgba(56,189,248,0.45) !important;
}
hr { border-color: rgba(148,163,184,0.12); }
</style>
"""


@st.cache_data(show_spinner=False)
def load_processed() -> pd.DataFrame:
    data = pd.read_csv(PROCESSED_PATH, parse_dates=["Date"])
    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None).dt.normalize()
    data["Ticker"] = data["Ticker"].astype(str).str.upper()
    return data.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def refresh_dataset() -> None:
    raw = download_stock_data(TICKERS, START_DATE, default_end_date())
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no rows.")
    save_raw_data(raw)
    processed = preprocess_stock_data(raw)
    save_processed(processed)
    load_processed.clear()


def filter_data(data: pd.DataFrame, tickers: list[str], start: date, end: date) -> pd.DataFrame:
    mask = (
        data["Ticker"].isin(tickers)
        & (data["Date"].dt.date >= start)
        & (data["Date"].dt.date <= end)
    )
    return data.loc[mask].copy()


def _safe_div(numer: float, denom: float) -> float:
    if denom == 0 or pd.isna(denom):
        return np.nan
    return numer / denom


def compute_metrics(filtered: pd.DataFrame, benchmark: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    bench_returns = None
    if benchmark is not None and not benchmark.empty:
        bench_returns = benchmark.set_index("Date")["Daily_Return"]

    for ticker, stock in filtered.groupby("Ticker"):
        stock = stock.sort_values("Date")
        close = stock["Close"]
        returns = stock["Daily_Return"].dropna()
        if close.empty:
            continue

        start_price = float(close.iloc[0])
        end_price = float(close.iloc[-1])
        period_return = _safe_div(end_price, start_price) - 1
        n_days = max(len(returns), 1)
        years = n_days / TRADING_DAYS
        cagr = (end_price / start_price) ** (1 / years) - 1 if start_price > 0 and years > 0 else np.nan
        ann_vol = float(returns.std() * np.sqrt(TRADING_DAYS)) if len(returns) else np.nan
        ann_return = float(returns.mean() * TRADING_DAYS) if len(returns) else np.nan
        sharpe = _safe_div(ann_return, ann_vol)
        downside = returns[returns < 0]
        sortino = _safe_div(ann_return, float(downside.std() * np.sqrt(TRADING_DAYS)) if len(downside) else np.nan)
        wealth = (1 + returns).cumprod()
        max_dd = float((wealth / wealth.cummax() - 1).min()) if len(wealth) else np.nan
        var_95 = float(returns.quantile(0.05)) if len(returns) else np.nan
        win_rate = float((returns > 0).mean()) if len(returns) else np.nan
        best_day = float(returns.max()) if len(returns) else np.nan
        worst_day = float(returns.min()) if len(returns) else np.nan

        beta = np.nan
        corr_spy = np.nan
        if bench_returns is not None and ticker != BENCHMARK:
            aligned = pd.concat(
                [stock.set_index("Date")["Daily_Return"], bench_returns],
                axis=1,
                keys=["stock", "bench"],
            ).dropna()
            if len(aligned) > 5 and aligned["bench"].var() > 0:
                beta = float(aligned["stock"].cov(aligned["bench"]) / aligned["bench"].var())
                corr_spy = float(aligned["stock"].corr(aligned["bench"]))

        last = stock.iloc[-1]
        rows.append(
            {
                "Ticker": ticker,
                "Name": COMPANY_INFO.get(ticker, {}).get("name", ticker),
                "Sector": COMPANY_INFO.get(ticker, {}).get("sector", "—"),
                "Last Price": end_price,
                "Start Price": start_price,
                "Period Return": period_return,
                "Abs Period Return": abs(period_return) if pd.notna(period_return) else 0.01,
                "CAGR": cagr,
                "Ann. Return": ann_return,
                "Ann. Volatility": ann_vol,
                "Sharpe": sharpe,
                "Sortino": sortino,
                "Max Drawdown": max_dd,
                "VaR 95%": var_95,
                "Win Rate": win_rate,
                "Best Day": best_day,
                "Worst Day": worst_day,
                "Beta vs SPY": beta,
                "Corr vs SPY": corr_spy,
                "Avg Volume": float(stock["Volume"].mean()),
                "RSI14": float(last["RSI14"]) if pd.notna(last["RSI14"]) else np.nan,
                "MA50": float(last["MA50"]) if pd.notna(last["MA50"]) else np.nan,
                "MA200": float(last["MA200"]) if pd.notna(last["MA200"]) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def trend_label(row: pd.Series) -> str:
    price, ma50, ma200, rsi = row["Last Price"], row["MA50"], row["MA200"], row["RSI14"]
    if pd.isna(ma50) or pd.isna(ma200):
        return "Insufficient history"
    if price > ma50 > ma200 and (pd.isna(rsi) or rsi < 70):
        return "Uptrend"
    if price < ma50 < ma200 and (pd.isna(rsi) or rsi > 30):
        return "Downtrend"
    if pd.notna(rsi) and rsi >= 70:
        return "Overbought"
    if pd.notna(rsi) and rsi <= 30:
        return "Oversold"
    return "Neutral"


def format_metrics_table(metrics: pd.DataFrame) -> pd.DataFrame:
    table = metrics.copy()
    table["Trend"] = table.apply(trend_label, axis=1)
    display_cols = [
        "Ticker",
        "Name",
        "Sector",
        "Last Price",
        "Period Return",
        "CAGR",
        "Ann. Volatility",
        "Sharpe",
        "Sortino",
        "Max Drawdown",
        "VaR 95%",
        "Win Rate",
        "Beta vs SPY",
        "RSI14",
        "Trend",
    ]
    return table[display_cols]


def show_chart(fig, key: str, **kwargs) -> None:
    st.plotly_chart(fig, width="stretch", key=key, **kwargs)


def render_header(data: pd.DataFrame) -> None:
    start = data["Date"].min().date()
    end = data["Date"].max().date()
    st.markdown(
        f"""
        <div class="hero">
          <h1>Tech Stock Intelligence</h1>
          <p>Full-market view of prices, returns, risk, and technicals · {start:%d %b %Y} to {end:%d %b %Y} · {data['Ticker'].nunique()} symbols</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(filtered: pd.DataFrame, metrics: pd.DataFrame, selected: list[str]) -> None:
    best = metrics.loc[metrics["Period Return"].idxmax()]
    worst = metrics.loc[metrics["Period Return"].idxmin()]
    spy_row = metrics[metrics["Ticker"] == BENCHMARK]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Best performer", best["Ticker"], f"{best['Period Return']:.1%}")
    c2.metric("Weakest performer", worst["Ticker"], f"{worst['Period Return']:.1%}")
    c3.metric("Median period return", f"{metrics['Period Return'].median():.1%}")
    c4.metric("Median volatility", f"{metrics['Ann. Volatility'].median():.1%}")
    if not spy_row.empty:
        c5.metric("SPY period return", f"{spy_row.iloc[0]['Period Return']:.1%}")
    else:
        c5.metric("Names selected", str(len(selected)))

    st.markdown("##### Snapshot cards")
    card_tickers = selected[:8]
    cols = st.columns(min(4, len(card_tickers)))
    for i, ticker in enumerate(card_tickers):
        stock = filtered[filtered["Ticker"] == ticker].sort_values("Date")
        row = metrics[metrics["Ticker"] == ticker].iloc[0]
        with cols[i % len(cols)]:
            st.metric(
                f"{ticker} · {row['Name']}",
                f"${row['Last Price']:.2f}",
                f"{row['Period Return']:.1%}",
            )
            show_chart(sparkline(stock, PALETTE[i % len(PALETTE)]), f"spark_{ticker}", config={"displayModeBar": False})
            rsi_text = f" · RSI {row['RSI14']:.0f}" if pd.notna(row["RSI14"]) else ""
            st.caption(f"Sharpe {row['Sharpe']:.2f}{rsi_text}")

    left, right = st.columns((1.45, 1))
    with left:
        show_chart(normalized_performance(filtered, selected), "overview_normalized")
    with right:
        show_chart(ranking_bar(metrics[metrics["Ticker"].isin(selected)]), "overview_ranking")

    show_chart(line_chart(filtered, "Cumulative_Return", "Cumulative Returns", "Cumulative Return", selected), "overview_cumulative")


def render_prices(filtered: pd.DataFrame, selected: list[str]) -> None:
    focus = st.selectbox("Focus ticker", selected, key="price_focus")
    stock = filtered[filtered["Ticker"] == focus].sort_values("Date")
    show_chart(candlestick_chart(stock, focus), "prices_candles")

    left, right = st.columns(2)
    with left:
        show_chart(line_chart(filtered, "Close", "Closing Prices", "Price (USD)", selected), "prices_close")
    with right:
        show_chart(normalized_performance(filtered, selected), "prices_normalized")

    volume = filtered.copy()
    show_chart(line_chart(volume, "Volume", "Daily Volume", "Shares", selected), "prices_volume")


def render_returns(filtered: pd.DataFrame, selected: list[str]) -> None:
    left, right = st.columns(2)
    with left:
        show_chart(line_chart(filtered, "Cumulative_Return", "Cumulative Returns", "Cumulative Return", selected), "returns_cumulative")
    with right:
        show_chart(returns_histogram(filtered, selected), "returns_histogram")

    focus = st.selectbox("Monthly return heatmap", selected, key="month_focus")
    stock = filtered[filtered["Ticker"] == focus].sort_values("Date")
    show_chart(monthly_heatmap(stock, focus), "returns_monthly")


def render_risk(filtered: pd.DataFrame, metrics: pd.DataFrame, selected: list[str]) -> None:
    left, right = st.columns(2)
    with left:
        show_chart(volatility_chart(filtered, selected), "risk_volatility")
    with right:
        show_chart(drawdown_chart(filtered, selected), "risk_drawdown")

    left, right = st.columns(2)
    with left:
        if len(selected) > 1:
            show_chart(correlation_heatmap(filtered, selected), "risk_correlation")
        else:
            st.info("Select at least two tickers to view the correlation heatmap.")
    with right:
        show_chart(risk_return_scatter(metrics[metrics["Ticker"].isin(selected)]), "risk_scatter")

    if len(selected) > 1:
        returns = filtered.pivot(index="Date", columns="Ticker", values="Daily_Return")[selected]
        corr = returns.corr()
        mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
        pairs = corr.where(mask).stack()
        if not pairs.empty:
            high = pairs.idxmax()
            low = pairs.idxmin()
            a, b = st.columns(2)
            a.info(f"Highest correlation: **{high[0]} & {high[1]}** ({pairs.max():.2f})")
            b.info(f"Lowest correlation: **{low[0]} & {low[1]}** ({pairs.min():.2f})")


def render_technicals(filtered: pd.DataFrame, metrics: pd.DataFrame, selected: list[str]) -> None:
    focus = st.selectbox("Technical focus ticker", selected, key="tech_focus")
    stock = filtered[filtered["Ticker"] == focus].sort_values("Date")
    row = metrics[metrics["Ticker"] == focus].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RSI 14", f"{row['RSI14']:.1f}" if pd.notna(row["RSI14"]) else "—")
    c2.metric("MA50", f"${row['MA50']:.2f}" if pd.notna(row["MA50"]) else "—")
    c3.metric("MA200", f"${row['MA200']:.2f}" if pd.notna(row["MA200"]) else "—")
    c4.metric("Trend read", trend_label(row))

    show_chart(bollinger_chart(stock, focus), "tech_bollinger")
    left, right = st.columns(2)
    with left:
        show_chart(rsi_chart(stock, focus), "tech_rsi")
    with right:
        show_chart(macd_chart(stock, focus), "tech_macd")

    signal_table = format_metrics_table(metrics[metrics["Ticker"].isin(selected)])[
        ["Ticker", "Last Price", "RSI14", "Period Return", "Trend"]
    ]
    st.dataframe(
        signal_table,
        width="stretch",
        hide_index=True,
        column_config={
            "Last Price": st.column_config.NumberColumn(format="dollar"),
            "RSI14": st.column_config.NumberColumn("RSI 14", format="%.1f"),
            "Period Return": st.column_config.NumberColumn(format="percent"),
        },
    )


def render_comparison(metrics: pd.DataFrame, selected: list[str]) -> None:
    table = format_metrics_table(metrics[metrics["Ticker"].isin(selected)]).sort_values("Period Return", ascending=False)
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Last Price": st.column_config.NumberColumn(format="dollar"),
            "Period Return": st.column_config.NumberColumn(format="percent"),
            "CAGR": st.column_config.NumberColumn(format="percent"),
            "Ann. Volatility": st.column_config.NumberColumn(format="percent"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Sortino": st.column_config.NumberColumn(format="%.2f"),
            "Max Drawdown": st.column_config.NumberColumn(format="percent"),
            "VaR 95%": st.column_config.NumberColumn(format="percent"),
            "Win Rate": st.column_config.NumberColumn(format="percent"),
            "Beta vs SPY": st.column_config.NumberColumn(format="%.2f"),
            "RSI14": st.column_config.NumberColumn("RSI 14", format="%.1f"),
        },
    )
    st.download_button(
        "Download comparison CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="tech_stock_comparison.csv",
        mime="text/csv",
    )

    leaders = table.head(3)
    st.markdown("##### Period leaders")
    cols = st.columns(len(leaders))
    for col, (_, row) in zip(cols, leaders.iterrows()):
        col.metric(f"{row['Ticker']} · {row['Name']}", f"{row['Period Return']:.1%}", f"Sharpe {row['Sharpe']:.2f}")


def render_data(filtered: pd.DataFrame) -> None:
    st.caption("Filtered rows from the processed dataset, including engineered indicators.")
    show_cols = [
        "Date",
        "Ticker",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return",
        "Cumulative_Return",
        "MA20",
        "MA50",
        "MA200",
        "Volatility_21",
        "RSI14",
        "MACD",
        "Drawdown",
    ]
    view = filtered[show_cols].sort_values(["Date", "Ticker"], ascending=[False, True]).copy()
    view["Date"] = pd.to_datetime(view["Date"]).dt.date
    st.dataframe(
        view,
        width="stretch",
        hide_index=True,
        height=480,
        column_config={
            "Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Open": st.column_config.NumberColumn(format="$%.2f"),
            "High": st.column_config.NumberColumn(format="$%.2f"),
            "Low": st.column_config.NumberColumn(format="$%.2f"),
            "Close": st.column_config.NumberColumn(format="$%.2f"),
            "Volume": st.column_config.NumberColumn(format="localized"),
            "Daily_Return": st.column_config.NumberColumn(format="percent"),
            "Cumulative_Return": st.column_config.NumberColumn(format="percent"),
            "MA20": st.column_config.NumberColumn(format="$%.2f"),
            "MA50": st.column_config.NumberColumn(format="$%.2f"),
            "MA200": st.column_config.NumberColumn(format="$%.2f"),
            "Volatility_21": st.column_config.NumberColumn(format="percent"),
            "RSI14": st.column_config.NumberColumn("RSI 14", format="%.1f"),
            "MACD": st.column_config.NumberColumn(format="%.2f"),
            "Drawdown": st.column_config.NumberColumn(format="percent"),
        },
    )
    st.download_button(
        "Download filtered data",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="filtered_tech_stock_data.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="Tech Stock Intelligence",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        data = load_processed()
    except FileNotFoundError:
        st.error("Processed data is missing. Run `python download_data.py` and `python preprocess_data.py`.")
        return

    render_header(data)

    available = [ticker for ticker in TICKERS if ticker in set(data["Ticker"])]
    min_date = data["Date"].min().date()
    max_date = data["Date"].max().date()

    with st.sidebar:
        st.markdown("### Controls")
        universe = st.radio("Universe", ["Core 6", "All tech", "Custom"], index=0)
        if universe == "Core 6":
            default = [t for t in CORE_TICKERS if t in available]
        elif universe == "All tech":
            default = [t for t in available if t != BENCHMARK]
        else:
            default = [t for t in CORE_TICKERS if t in available]

        selected = st.multiselect("Tickers", available, default=default)
        include_spy = st.checkbox("Include SPY benchmark", value=True)
        if include_spy and BENCHMARK in available and BENCHMARK not in selected:
            analysis_tickers = selected + [BENCHMARK]
        else:
            analysis_tickers = selected

        date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
        else:
            start_date, end_date = min_date, max_date

        st.markdown("---")
        st.caption(f"Dataset through **{max_date:%d %b %Y}**")
        if st.button("Refresh latest market data", width="stretch"):
            with st.spinner("Downloading and rebuilding indicators..."):
                try:
                    refresh_dataset()
                    st.success("Market data refreshed.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Refresh failed: {exc}")

        st.markdown("---")
        st.caption("Prices are split/dividend adjusted. Risk stats use the selected window.")

    if not selected:
        st.warning("Select at least one ticker to analyze.")
        return

    filtered = filter_data(data, analysis_tickers, start_date, end_date)
    if filtered.empty:
        st.warning("No rows in the selected date range.")
        return

    benchmark = filter_data(data, [BENCHMARK], start_date, end_date) if BENCHMARK in set(data["Ticker"]) else None
    metrics = compute_metrics(filtered, benchmark)
    selected_metrics = metrics[metrics["Ticker"].isin(selected)]

    tabs = st.tabs(
        [
            "Overview",
            "Prices & Volume",
            "Returns",
            "Risk & Correlation",
            "Technicals",
            "Comparison",
            "Data Explorer",
        ]
    )
    with tabs[0]:
        render_overview(filtered[filtered["Ticker"].isin(selected)], selected_metrics, selected)
    with tabs[1]:
        render_prices(filtered[filtered["Ticker"].isin(selected)], selected)
    with tabs[2]:
        render_returns(filtered[filtered["Ticker"].isin(selected)], selected)
    with tabs[3]:
        render_risk(filtered[filtered["Ticker"].isin(selected + ([BENCHMARK] if include_spy and BENCHMARK not in selected else []))], metrics, selected)
    with tabs[4]:
        render_technicals(filtered[filtered["Ticker"].isin(selected)], selected_metrics, selected)
    with tabs[5]:
        render_comparison(metrics, selected)
    with tabs[6]:
        render_data(filtered[filtered["Ticker"].isin(selected)])


if __name__ == "__main__":
    main()
