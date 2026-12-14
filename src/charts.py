"""Interactive Plotly visualization builders for the FinTech dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.evaluation import BacktestSummary
from src.models import ForecastBundle

_THEME_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17, 24, 39, 0.55)",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#E5E7EB", size=12),
    hovermode="x unified",
    margin=dict(l=16, r=16, t=42, b=16),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)


def build_price_forecast_chart(
    feat_df: pd.DataFrame,
    bundle: ForecastBundle,
    currency_symbol: str,
    show_bollinger: bool = True,
    history_days: int = 160,
) -> go.Figure:
    """Create a candlestick + indicators + volume + confidence-cone forecast chart."""
    recent = feat_df.tail(history_days)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.76, 0.24],
    )

    fig.add_trace(
        go.Candlestick(
            x=recent.index,
            open=recent["Open"],
            high=recent["High"],
            low=recent["Low"],
            close=recent["Close"],
            name="Price (OHLC)",
            increasing_line_color="#10B981",
            decreasing_line_color="#EF4444",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["sma_20"],
            name="SMA 20",
            line=dict(color="#38BDF8", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["sma_50"],
            name="SMA 50",
            line=dict(color="#F59E0B", width=1.6),
        ),
        row=1,
        col=1,
    )

    if show_bollinger and "bb_upper" in recent.columns:
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["bb_upper"],
                name="Bollinger Upper",
                line=dict(color="rgba(148, 163, 184, 0.35)", width=1, dash="dot"),
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["bb_lower"],
                name="Bollinger Band",
                line=dict(color="rgba(148, 163, 184, 0.35)", width=1, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(148, 163, 184, 0.08)",
            ),
            row=1,
            col=1,
        )

    # Bridge last observed close to future forecast trajectory
    last_date = recent.index[-1]
    last_close = float(recent["Close"].iloc[-1])
    cone_x = [last_date, *list(bundle.future_dates)]
    f_mid = [last_close, *list(bundle.future_prices)]
    f_80_hi = [last_close, *list(bundle.ci_80_high)]
    f_80_lo = [last_close, *list(bundle.ci_80_low)]
    f_95_hi = [last_close, *list(bundle.ci_95_high)]
    f_95_lo = [last_close, *list(bundle.ci_95_low)]

    # 95% confidence band
    fig.add_trace(
        go.Scatter(
            x=cone_x + cone_x[::-1],
            y=f_95_hi + f_95_lo[::-1],
            fill="toself",
            fillcolor="rgba(168, 85, 247, 0.14)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% Confidence Band",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    # 80% confidence band
    fig.add_trace(
        go.Scatter(
            x=cone_x + cone_x[::-1],
            y=f_80_hi + f_80_lo[::-1],
            fill="toself",
            fillcolor="rgba(168, 85, 247, 0.25)",
            line=dict(color="rgba(0,0,0,0)"),
            name="80% Confidence Band",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    # Mean forecast path
    fig.add_trace(
        go.Scatter(
            x=cone_x,
            y=f_mid,
            name=f"{len(bundle.future_dates)}D AI Forecast",
            mode="lines+markers",
            line=dict(color="#C084FC", width=2.8),
            marker=dict(size=6, color="#E9D5FF"),
        ),
        row=1,
        col=1,
    )

    # Volume bars colored by candle direction
    vol_colors = [
        "rgba(16, 185, 129, 0.55)" if c >= o else "rgba(239, 68, 68, 0.55)"
        for o, c in zip(recent["Open"], recent["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=recent.index,
            y=recent["Volume"],
            name="Volume",
            marker_color=vol_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        **_THEME_LAYOUT,
        height=560,
        xaxis_rangeslider_visible=False,
        yaxis_title=f"Price ({currency_symbol.strip()})",
        yaxis2_title="Volume",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    return fig


def build_validation_chart(bundle: ForecastBundle, currency_symbol: str) -> go.Figure:
    """Plot out-of-sample actual vs. predicted prices and prediction error."""
    target_dates = bundle.test_dates + pd.Timedelta(days=1)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
    )

    fig.add_trace(
        go.Scatter(
            x=target_dates,
            y=bundle.test_actual_next_prices,
            name="Actual Next-Day Price",
            line=dict(color="#10B981", width=2.2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=target_dates,
            y=bundle.test_pred_next_prices,
            name="Predicted Price",
            line=dict(color="#A855F7", width=2.0, dash="dash"),
        ),
        row=1,
        col=1,
    )

    pct_error = ((bundle.test_pred_next_prices - bundle.test_actual_next_prices) / bundle.test_actual_next_prices) * 100.0
    err_colors = ["#10B981" if abs(e) < 2.0 else "#F59E0B" for e in pct_error]
    fig.add_trace(
        go.Bar(
            x=target_dates,
            y=pct_error,
            name="Prediction Error (%)",
            marker_color=err_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        **_THEME_LAYOUT,
        height=500,
        yaxis_title=f"Price ({currency_symbol.strip()})",
        yaxis2_title="Error (%)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    return fig


def build_technical_chart(feat_df: pd.DataFrame, history_days: int = 180) -> go.Figure:
    """Create multi-panel RSI, MACD, and Annualized Volatility chart."""
    recent = feat_df.tail(history_days)
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("RSI (14) Momentum", "MACD (12, 26, 9)", "20-Day Annualized Volatility (%)"),
    )

    # RSI
    fig.add_trace(
        go.Scatter(x=recent.index, y=recent["rsi_14"], name="RSI(14)", line=dict(color="#38BDF8", width=2)),
        row=1,
        col=1,
    )
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, row=1, col=1)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(16, 185, 129, 0.12)", line_width=0, row=1, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#EF4444", row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#10B981", row=1, col=1)

    # MACD
    hist_colors = ["#10B981" if v >= 0 else "#EF4444" for v in recent["macd_hist"].fillna(0.0)]
    fig.add_trace(
        go.Bar(x=recent.index, y=recent["macd_hist"], name="Histogram", marker_color=hist_colors),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent.index, y=recent["macd"], name="MACD", line=dict(color="#A855F7", width=1.8)),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent.index, y=recent["macd_signal"], name="Signal", line=dict(color="#F59E0B", width=1.5)),
        row=2,
        col=1,
    )

    # Volatility
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["volatility_20"] * 100.0,
            name="Volatility (%)",
            line=dict(color="#F472B6", width=2),
            fill="tozeroy",
            fillcolor="rgba(244, 114, 182, 0.15)",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(**_THEME_LAYOUT, height=620)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    return fig


def build_backtest_chart(backtest: BacktestSummary) -> go.Figure:
    """Plot cumulative strategy equity vs. Buy & Hold and drawdown curve."""
    eq = backtest.equity_df
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.7, 0.3],
    )

    fig.add_trace(
        go.Scatter(
            x=eq["Date"],
            y=eq["Strategy_Equity"],
            name="AI Strategy (Base 100)",
            line=dict(color="#A855F7", width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq["Date"],
            y=eq["BuyHold_Equity"],
            name="Buy & Hold (Base 100)",
            line=dict(color="#38BDF8", width=2.0, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq["Date"],
            y=eq["Drawdown_Pct"],
            name="Strategy Drawdown (%)",
            line=dict(color="#EF4444", width=1.6),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.18)",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        **_THEME_LAYOUT,
        height=500,
        yaxis_title="Portfolio Value ($100 Start)",
        yaxis2_title="Drawdown (%)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    return fig


def build_feature_importance_chart(imp_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of top predictive features."""
    top_df = imp_df.head(12).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top_df["Importance"],
            y=top_df["Feature"],
            orientation="h",
            marker=dict(
                color=top_df["Importance"],
                colorscale="Purples",
            ),
            text=[f"{v:.1f}%" for v in top_df["Importance"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        **_THEME_LAYOUT,
        height=380,
        title="Top Predictive Drivers (Feature Importance %)",
        xaxis_title="Relative Importance (%)",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    return fig


def build_simple_forecast_chart(
    df: pd.DataFrame,
    bundle: ForecastBundle,
    currency_symbol: str,
    history_days: int = 120,
    chart_style: str = "Smooth Line",
    show_trend_line: bool = True,
) -> go.Figure:
    """Create a zoomed, rich consumer price-and-forecast chart with trading activity."""
    recent = df.tail(history_days).copy()
    last_date = recent.index[-1]
    last_close = float(recent["Close"].iloc[-1])
    target_price = float(bundle.future_prices[-1])
    target_pct = ((target_price / last_close) - 1.0) * 100.0

    is_up = target_price >= last_close
    forecast_color = "#10B981" if is_up else "#F43F5E"
    band_fill = "rgba(16, 185, 129, 0.18)" if is_up else "rgba(244, 63, 94, 0.18)"

    # Tight vertical bounds so price movement fills the chart instead of flattening near y=0
    hist_low = float(recent["Low"].min() if chart_style == "Detailed Candles" else recent["Close"].min())
    hist_high = float(recent["High"].max() if chart_style == "Detailed Candles" else recent["Close"].max())
    all_low = min(hist_low, float(bundle.ci_80_low.min()))
    all_high = max(hist_high, float(bundle.ci_80_high.max()))
    span = max(all_high - all_low, last_close * 0.04)
    y_min = max(0.0, all_low - span * 0.12)
    y_max = all_high + span * 0.14

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.78, 0.22],
    )

    if chart_style == "Detailed Candles":
        fig.add_trace(
            go.Candlestick(
                x=recent.index,
                open=recent["Open"],
                high=recent["High"],
                low=recent["Low"],
                close=recent["Close"],
                name="Daily Price",
                increasing_line_color="#10B981",
                decreasing_line_color="#F43F5E",
            ),
            row=1,
            col=1,
        )
    else:
        # Baseline at y_min keeps area fill bounded to the zoomed chart window
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=[y_min] * len(recent),
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["Close"],
                name="Past Price",
                mode="lines",
                line=dict(color="#38BDF8", width=2.8),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.14)",
                hovertemplate=f"%{{x|%b %d, %Y}}<br>Price: {currency_symbol}%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_trend_line and len(df) >= 20:
        avg_20 = df["Close"].rolling(20).mean().reindex(recent.index)
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=avg_20,
                name="1-Month Average",
                mode="lines",
                line=dict(color="#F59E0B", width=1.6, dash="dot"),
                hovertemplate=f"%{{x|%b %d, %Y}}<br>1M Avg: {currency_symbol}%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    cone_x = [last_date, *list(bundle.future_dates)]
    f_mid = [last_close, *list(bundle.future_prices)]
    f_hi = [last_close, *list(bundle.ci_80_high)]
    f_lo = [last_close, *list(bundle.ci_80_low)]

    # Likely range band (80% interval)
    fig.add_trace(
        go.Scatter(
            x=cone_x + cone_x[::-1],
            y=f_hi + f_lo[::-1],
            fill="toself",
            fillcolor=band_fill,
            line=dict(color="rgba(0,0,0,0)"),
            name="Likely Price Range",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # Forecast trajectory
    fig.add_trace(
        go.Scatter(
            x=cone_x,
            y=f_mid,
            name="Estimated Price",
            mode="lines+markers",
            line=dict(color=forecast_color, width=3.0, dash="dash"),
            marker=dict(size=7, color=forecast_color, line=dict(color="#0B1120", width=1)),
            hovertemplate=f"%{{x|%b %d, %Y}}<br>Estimate: {currency_symbol}%{{y:,.2f}}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Current price reference line & end target callout
    fig.add_hline(
        y=last_close,
        line_dash="dot",
        line_color="rgba(148, 163, 184, 0.55)",
        annotation_text=f"Today: {currency_symbol}{last_close:,.2f}",
        annotation_position="top left",
        annotation_font=dict(color="#CBD5E1", size=11),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=bundle.future_dates[-1],
        y=target_price,
        text=f"Est: {currency_symbol}{target_price:,.2f} ({target_pct:+.1f}%)",
        showarrow=True,
        arrowhead=2,
        arrowcolor=forecast_color,
        ax=-15,
        ay=-32 if is_up else 32,
        bgcolor="rgba(17, 24, 39, 0.9)",
        bordercolor=forecast_color,
        borderwidth=1,
        font=dict(color="#F9FAFB", size=11),
        row=1,
        col=1,
    )

    # Bottom trading activity (volume) bars
    vol_colors = [
        "rgba(16, 185, 129, 0.50)" if c >= o else "rgba(244, 63, 94, 0.50)"
        for o, c in zip(recent["Open"], recent["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=recent.index,
            y=recent["Volume"],
            name="Trading Activity",
            marker_color=vol_colors,
            showlegend=False,
            hovertemplate="%{x|%b %d, %Y}<br>Volume: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        **_THEME_LAYOUT,
        height=500,
        xaxis_rangeslider_visible=False,
        yaxis_title=f"Price ({currency_symbol.strip()})",
        yaxis_range=[y_min, y_max],
        yaxis2_title="Activity",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
    fig.update_yaxes(showgrid=False, row=2, col=1)
    return fig


def build_recent_accuracy_chart(
    bundle: ForecastBundle,
    currency_symbol: str,
    days: int = 45,
) -> go.Figure:
    """Plot recent actual prices vs. what the AI estimated a day ahead."""
    dates = (bundle.test_dates + pd.Timedelta(days=1))[-days:]
    actual = bundle.test_actual_next_prices[-days:]
    pred = bundle.test_pred_next_prices[-days:]

    low = float(min(actual.min(), pred.min()))
    high = float(max(actual.max(), pred.max()))
    pad = max((high - low) * 0.14, low * 0.02)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=actual,
            name="Actual Price",
            mode="lines",
            line=dict(color="#38BDF8", width=2.4),
            hovertemplate=f"%{{x|%b %d, %Y}}<br>Actual: {currency_symbol}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=pred,
            name="Past AI Estimate",
            mode="lines",
            line=dict(color="#C084FC", width=2.2, dash="dash"),
            hovertemplate=f"%{{x|%b %d, %Y}}<br>Estimated: {currency_symbol}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.update_layout(
        **_THEME_LAYOUT,
        height=310,
        title=f"Recent Track Record (Last {len(dates)} Market Days)",
        yaxis_title=f"Price ({currency_symbol.strip()})",
        yaxis_range=[max(0.0, low - pad), high + pad],
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    return fig
