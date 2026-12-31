"""Plotly chart builders for the Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = [
    "#38BDF8",
    "#34D399",
    "#FBBF24",
    "#F472B6",
    "#A78BFA",
    "#FB7185",
    "#2DD4BF",
    "#F97316",
    "#60A5FA",
    "#C084FC",
    "#4ADE80",
    "#F43F5E",
    "#22D3EE",
    "#EAB308",
    "#818CF8",
    "#FB923C",
    "#94A3B8",
]

LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(16,24,39,0.55)",
    font=dict(color="#E5E7EB", family="Inter, Segoe UI, sans-serif"),
    margin=dict(l=48, r=36, t=92, b=48),
    legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified",
    title=dict(x=0, xanchor="left", y=0.98, yanchor="top", pad=dict(b=18)),
)


def _color_map(tickers: list[str]) -> dict[str, str]:
    return {ticker: PALETTE[i % len(PALETTE)] for i, ticker in enumerate(tickers)}


def apply_layout(fig: go.Figure, title: str, yaxis: str | None = None) -> go.Figure:
    layout = dict(LAYOUT)
    layout["title"] = {**LAYOUT["title"], "text": title}
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    if yaxis:
        fig.update_yaxes(title=yaxis)
    return fig


def line_chart(df: pd.DataFrame, y: str, title: str, yaxis: str, tickers: list[str]) -> go.Figure:
    colors = _color_map(tickers)
    fig = go.Figure()
    for ticker in tickers:
        stock = df[df["Ticker"] == ticker]
        fig.add_trace(
            go.Scatter(
                x=stock["Date"],
                y=stock[y],
                name=ticker,
                mode="lines",
                line=dict(width=2.2, color=colors[ticker]),
            )
        )
    return apply_layout(fig, title, yaxis)


def normalized_performance(df: pd.DataFrame, tickers: list[str]) -> go.Figure:
    fig = go.Figure()
    colors = _color_map(tickers)
    for ticker in tickers:
        stock = df[df["Ticker"] == ticker].sort_values("Date")
        if stock.empty:
            continue
        base = stock["Close"].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=stock["Date"],
                y=stock["Close"] / base * 100,
                name=ticker,
                mode="lines",
                line=dict(width=2.2, color=colors[ticker]),
            )
        )
    return apply_layout(fig, "Normalized Performance (Start = 100)", "Index")


def candlestick_chart(stock: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
    )
    fig.add_trace(
        go.Candlestick(
            x=stock["Date"],
            open=stock["Open"],
            high=stock["High"],
            low=stock["Low"],
            close=stock["Close"],
            name=ticker,
            increasing_line_color="#34D399",
            decreasing_line_color="#FB7185",
        ),
        row=1,
        col=1,
    )
    for col, color, label in [
        ("MA20", "#38BDF8", "MA20"),
        ("MA50", "#FBBF24", "MA50"),
        ("MA200", "#F472B6", "MA200"),
    ]:
        fig.add_trace(
            go.Scatter(x=stock["Date"], y=stock[col], name=label, line=dict(width=1.6, color=color)),
            row=1,
            col=1,
        )
    colors = ["#34D399" if close >= open_ else "#FB7185" for open_, close in zip(stock["Open"], stock["Close"])]
    fig.add_trace(
        go.Bar(x=stock["Date"], y=stock["Volume"], name="Volume", marker_color=colors, opacity=0.75),
        row=2,
        col=1,
    )
    layout = dict(LAYOUT)
    layout["title"] = {**LAYOUT["title"], "text": f"{ticker} Candles, Moving Averages, and Volume"}
    fig.update_layout(**layout, xaxis_rangeslider_visible=False)
    fig.update_yaxes(title="Price (USD)", row=1, col=1)
    fig.update_yaxes(title="Volume", row=2, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    return fig


def returns_histogram(df: pd.DataFrame, tickers: list[str]) -> go.Figure:
    fig = go.Figure()
    colors = _color_map(tickers)
    for ticker in tickers:
        stock = df[df["Ticker"] == ticker]
        fig.add_trace(
            go.Histogram(
                x=stock["Daily_Return"].dropna(),
                name=ticker,
                opacity=0.55,
                marker_color=colors[ticker],
                nbinsx=60,
            )
        )
    fig.update_layout(barmode="overlay")
    return apply_layout(fig, "Distribution of Daily Returns", "Frequency")


def correlation_heatmap(df: pd.DataFrame, tickers: list[str]) -> go.Figure:
    returns = df[df["Ticker"].isin(tickers)].pivot(index="Date", columns="Ticker", values="Daily_Return")
    returns = returns.reindex(columns=tickers)
    corr = returns.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    layout = dict(LAYOUT)
    layout["title"] = {**LAYOUT["title"], "text": "Correlation of Daily Returns"}
    fig.update_layout(**layout)
    return fig


def drawdown_chart(df: pd.DataFrame, tickers: list[str]) -> go.Figure:
    return line_chart(df, "Drawdown", "Drawdown from Peak", "Drawdown", tickers)


def volatility_chart(df: pd.DataFrame, tickers: list[str]) -> go.Figure:
    plot_df = df.copy()
    plot_df["Volatility_21"] = plot_df["Volatility_21"] * 100
    return line_chart(plot_df, "Volatility_21", "21-Day Rolling Volatility", "Volatility (%)", tickers)


def risk_return_scatter(metrics: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        metrics,
        x="Ann. Volatility",
        y="Ann. Return",
        text="Ticker",
        size="Abs Period Return",
        color="Sharpe",
        color_continuous_scale="Tealgrn",
        hover_data=["Period Return", "Max Drawdown", "Sharpe"],
    )
    fig.update_traces(textposition="top center", marker=dict(line=dict(width=1, color="#0F172A")))
    layout = dict(LAYOUT)
    layout["title"] = {**LAYOUT["title"], "text": "Risk vs Return"}
    fig.update_layout(**layout)
    fig.update_xaxes(title="Annualized Volatility", tickformat=".0%")
    fig.update_yaxes(title="Annualized Return", tickformat=".0%")
    return fig


def ranking_bar(metrics: pd.DataFrame) -> go.Figure:
    ranked = metrics.sort_values("Period Return", ascending=True)
    colors = ["#34D399" if value >= 0 else "#FB7185" for value in ranked["Period Return"]]
    fig = go.Figure(
        go.Bar(
            x=ranked["Period Return"],
            y=ranked["Ticker"],
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1%}" for value in ranked["Period Return"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    layout = dict(LAYOUT)
    layout["title"] = {**LAYOUT["title"], "text": "Period Return Ranking"}
    layout["margin"] = dict(l=48, r=88, t=72, b=48)
    fig.update_layout(**layout)
    fig.update_xaxes(tickformat=".0%", title="Period Return")
    return fig


def monthly_heatmap(stock: pd.DataFrame, ticker: str) -> go.Figure:
    monthly = stock.set_index("Date")["Close"].resample("ME").last().pct_change().dropna()
    table = monthly.to_frame("Return")
    table["Year"] = table.index.year
    table["Month"] = table.index.strftime("%b")
    pivot = table.pivot(index="Year", columns="Month", values="Return")
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot = pivot.reindex(columns=[m for m in month_order if m in pivot.columns])
    fig = px.imshow(
        pivot,
        text_auto=".1%",
        color_continuous_scale="RdYlGn",
        aspect="auto",
        origin="lower",
    )
    layout = dict(LAYOUT)
    layout["title"] = {**LAYOUT["title"], "text": f"{ticker} Monthly Returns"}
    fig.update_layout(**layout)
    return fig


def rsi_chart(stock: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["RSI14"], name="RSI 14", line=dict(color="#38BDF8", width=2)))
    fig.add_hline(y=70, line_dash="dash", line_color="#FB7185", annotation_text="Overbought 70")
    fig.add_hline(y=30, line_dash="dash", line_color="#34D399", annotation_text="Oversold 30")
    fig.update_yaxes(range=[0, 100])
    return apply_layout(fig, f"{ticker} RSI (14)", "RSI")


def macd_chart(stock: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.62, 0.38])
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["Close"], name="Close", line=dict(color="#E5E7EB", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["MACD"], name="MACD", line=dict(color="#38BDF8", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["MACD_Signal"], name="Signal", line=dict(color="#FBBF24", width=2)), row=2, col=1)
    colors = ["#34D399" if value >= 0 else "#FB7185" for value in stock["MACD_Hist"].fillna(0)]
    fig.add_trace(go.Bar(x=stock["Date"], y=stock["MACD_Hist"], name="Histogram", marker_color=colors), row=2, col=1)
    layout = dict(LAYOUT)
    layout["title"] = {**LAYOUT["title"], "text": f"{ticker} MACD"}
    fig.update_layout(**layout)
    fig.update_yaxes(title="Price", row=1, col=1)
    fig.update_yaxes(title="MACD", row=2, col=1)
    return fig


def bollinger_chart(stock: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["BB_Upper"], name="Upper", line=dict(color="#64748B", width=1)))
    fig.add_trace(
        go.Scatter(
            x=stock["Date"],
            y=stock["BB_Lower"],
            name="Lower",
            line=dict(color="#64748B", width=1),
            fill="tonexty",
            fillcolor="rgba(56,189,248,0.12)",
        )
    )
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["BB_Mid"], name="Mid", line=dict(color="#FBBF24", width=1.4, dash="dot")))
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["Close"], name="Close", line=dict(color="#38BDF8", width=2.2)))
    return apply_layout(fig, f"{ticker} Bollinger Bands (20, 2σ)", "Price (USD)")


def sparkline(stock: pd.DataFrame, color: str) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=stock["Date"],
            y=stock["Close"],
            mode="lines",
            line=dict(color=color, width=2),
            fill="tozeroy",
            fillcolor="rgba(56,189,248,0.12)",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        height=70,
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig
