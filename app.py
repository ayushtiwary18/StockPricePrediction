"""QuantPulse AI — Industry-Grade Stock Forecasting & Strategy Dashboard."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.charts import (
    build_backtest_chart,
    build_feature_importance_chart,
    build_price_forecast_chart,
    build_technical_chart,
    build_validation_chart,
)
from src.config import DEFAULT_FEATURE_CONFIG, MARKET_PRESETS, MODEL_OPTIONS
from src.data_loader import TickerMetadata, fetch_ticker_metadata, load_market_data
from src.evaluation import compute_regression_metrics, run_trading_backtest
from src.features import build_supervised_dataset, compute_technical_indicators
from src.models import run_forecast_pipeline
from src.signals import generate_signal_report

st.set_page_config(
    page_title="QuantPulse AI • Stock Forecasting Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom FinTech styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        .hero-header {
            background: linear-gradient(135deg, rgba(168,85,247,0.16) 0%, rgba(56,189,248,0.10) 100%);
            border: 1px solid rgba(168,85,247,0.28);
            border-radius: 14px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.1rem;
        }
        .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0; color: #F9FAFB; }
        .hero-sub { font-size: 0.92rem; color: #CBD5E1; margin-top: 0.25rem; }
        .signal-pill {
            display: inline-block;
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.88rem;
            letter-spacing: 0.04em;
        }
        .pill-bullish { background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(16,185,129,0.45); }
        .pill-neutral { background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245,158,11,0.45); }
        .pill-bearish { background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(239,68,68,0.45); }
        .insight-card {
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 12px;
            padding: 1rem 1.2rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.75rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_large_number(value: float | None, currency_sym: str) -> str:
    """Format market capitalization cleanly (T / B / M)."""
    if value is None or value <= 0:
        return "N/A"
    for suffix, divisor in [("T", 1e12), ("B", 1e9), ("M", 1e6)]:
        if value >= divisor:
            return f"{currency_sym}{value / divisor:.2f}{suffix}"
    return f"{currency_sym}{value:,.0f}"


@st.cache_data(ttl=3600, show_spinner=False)
def cached_market_data(symbol: str, start_str: str, end_str: str) -> pd.DataFrame:
    """Cache downloaded OHLCV data for 1 hour to keep interactions snappy."""
    return load_market_data(symbol, start_str, end_str)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_metadata(symbol: str, latest_close: float, row_count: int) -> TickerMetadata:
    """Cache ticker metadata keyed by symbol and data footprint."""
    _ = (latest_close, row_count)
    return fetch_ticker_metadata(symbol)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_analysis(
    symbol: str,
    start_str: str,
    end_str: str,
    horizon: int,
    train_ratio: float,
    model_choice: str,
    tx_cost_bps: float,
    signal_threshold_pct: float,
):
    """Run feature engineering, model training, evaluation, signals, and backtest."""
    df = cached_market_data(symbol, start_str, end_str)
    meta = fetch_ticker_metadata(symbol, df=df)
    feat_df = compute_technical_indicators(df, DEFAULT_FEATURE_CONFIG)
    split = build_supervised_dataset(
        feat_df,
        horizon=horizon,
        train_ratio=train_ratio,
        lookback=DEFAULT_FEATURE_CONFIG.lookback_window,
    )
    bundle = run_forecast_pipeline(model_choice, df=df, split=split, train_ratio=train_ratio)
    metrics = compute_regression_metrics(
        actual_next_prices=bundle.test_actual_next_prices,
        pred_next_prices=bundle.test_pred_next_prices,
        anchor_prices=bundle.test_anchor_prices,
    )
    backtest = run_trading_backtest(
        dates=bundle.test_dates,
        anchor_prices=bundle.test_anchor_prices,
        actual_next_prices=bundle.test_actual_next_prices,
        pred_next_prices=bundle.test_pred_next_prices,
        transaction_cost_bps=tx_cost_bps,
        min_expected_return_pct=signal_threshold_pct,
    )
    signal = generate_signal_report(
        feat_df=feat_df,
        forecast_prices=bundle.future_prices,
        current_price=split.last_close,
        directional_accuracy=metrics.directional_accuracy,
    )
    return df, meta, feat_df, split, bundle, metrics, backtest, signal


# ---------------- SIDEBAR CONTROLS ----------------
with st.sidebar:
    st.markdown("## ⚙️ Studio Controls")

    st.markdown("**1. Choose Market & Ticker**")
    category = st.selectbox("Market Category", [*MARKET_PRESETS.keys(), "Custom Ticker"])
    if category == "Custom Ticker":
        stock = st.text_input(
            "Enter Ticker Symbol",
            value="AAPL",
            help="Examples: AAPL, NVDA, INFY.NS, TCS.NS, BTC-USD, SPY",
        ).strip().upper()
    else:
        stock = st.selectbox("Select Instrument", MARKET_PRESETS[category])

    st.markdown("**2. History & Forecast Horizon**")
    lookback_preset = st.radio(
        "Historical Window",
        ["3 Years", "5 Years", "10 Years", "Custom Dates"],
        index=1,
        horizontal=True,
    )
    today = date.today()
    preset_years = {"3 Years": 3, "5 Years": 5, "10 Years": 10}
    if lookback_preset in preset_years:
        end_date = today
        start_date = today - timedelta(days=365 * preset_years[lookback_preset])
    else:
        c_start, c_end = st.columns(2)
        start_date = c_start.date_input("Start", today - timedelta(days=365 * 5))
        end_date = c_end.date_input("End", today)

    horizon = st.select_slider(
        "Forecast Horizon (Trading Days)",
        options=[5, 7, 14, 21, 30],
        value=7,
    )

    st.markdown("**3. Forecasting Model**")
    model_choice = st.selectbox(
        "Architecture",
        MODEL_OPTIONS,
        index=0,
        help="Hybrid Ensemble combines LightGBM (technical tabular features) with a PyTorch LSTM (temporal sequences).",
    )

    with st.expander("Advanced Validation & Backtest"):
        train_pct = st.slider("Chronological Train Split (%)", min_value=60, max_value=85, value=80, step=5)
        show_bollinger = st.checkbox("Show Bollinger Bands", value=True)
        tx_cost_bps = st.slider("Transaction Cost (bps / trade)", min_value=0, max_value=50, value=10, step=5)
        signal_threshold_pct = st.slider(
            "Backtest Min Predicted Return (%)",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )

    if st.button("🔄 Refresh Live Market Data", width="stretch"):
        st.cache_data.clear()

    st.divider()
    st.caption(
        "⚠️ **Educational & Research Tool Only.** Forecasts use historical market patterns "
        "and carry uncertainty. Not financial or investment advice."
    )


# ---------------- RUN PIPELINE ----------------
if not stock:
    st.warning("Enter a valid ticker symbol in the sidebar to begin.")
    st.stop()

try:
    with st.spinner(f"Analyzing {stock} with {model_choice}..."):
        df, meta, feat_df, split, bundle, metrics, backtest, signal = cached_analysis(
            symbol=stock,
            start_str=start_date.isoformat(),
            end_str=end_date.isoformat(),
            horizon=horizon,
            train_ratio=train_pct / 100.0,
            model_choice=model_choice,
            tx_cost_bps=float(tx_cost_bps),
            signal_threshold_pct=float(signal_threshold_pct),
        )
except Exception as exc:
    st.error(f"Could not complete analysis for **{stock}**: {exc}")
    st.info("Tip: Verify the ticker symbol (e.g., `INFY.NS` for NSE India, `BTC-USD` for crypto) and ensure at least 1 year of history is selected.")
    st.stop()

csym = meta.currency_symbol
latest_close = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2])
daily_chg = latest_close - prev_close
daily_chg_pct = (daily_chg / prev_close) * 100.0
target_price = float(bundle.future_prices[-1])
target_pct = ((target_price / latest_close) - 1.0) * 100.0

# ---------------- HEADER & HERO KPI STRIP ----------------
st.markdown(
    f"""
    <div class="hero-header">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
            <div>
                <p class="hero-title">📈 QuantPulse AI — {meta.short_name} ({meta.symbol})</p>
                <p class="hero-sub">
                    {meta.sector} • {meta.exchange} • {meta.currency} •
                    {len(df):,} trading days analyzed ({df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')})
                </p>
            </div>
            <div>
                <span class="signal-pill pill-{signal.sentiment}">
                    {signal.action} • Conviction {signal.conviction_score}/100
                </span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Latest Close", f"{csym}{latest_close:,.2f}", f"{daily_chg:+.2f} ({daily_chg_pct:+.2f}%)")
k2.metric(f"{horizon}D Target Price", f"{csym}{target_price:,.2f}", f"{target_pct:+.2f}% expected")
k3.metric("Directional Hit Rate", f"{metrics.directional_accuracy:.1f}%", f"MAPE {metrics.mape:.2f}%")
k4.metric("Annualized Volatility", f"{signal.volatility_pct:.1f}%", f"RSI(14): {signal.rsi_value:.1f}")
k5.metric("Market Cap", _format_large_number(meta.market_cap, csym), signal.trend_regime)

# ---------------- MAIN 5-TAB WORKSPACE ----------------
tab_forecast, tab_validation, tab_technicals, tab_backtest, tab_screener = st.tabs(
    [
        "🔮 Forecast & Price Action",
        "📊 Model Validation",
        "🧭 Technical Workbench",
        "💼 Strategy Backtest",
        "🔎 Watchlist Screener",
    ]
)

with tab_forecast:
    st.plotly_chart(
        build_price_forecast_chart(feat_df, bundle, currency_symbol=csym, show_bollinger=show_bollinger),
        width="stretch",
    )

    col_insight, col_table = st.columns([1.05, 1.15], gap="large")
    with col_insight:
        st.subheader("🧠 AI Analyst Brief")
        st.progress(signal.conviction_score / 100.0, text=f"Composite Conviction Score: {signal.conviction_score} / 100 ({signal.action})")
        drivers_md = "\n".join([f"- {d}" for d in signal.drivers])
        st.markdown(f"<div class='insight-card'>\n\n{drivers_md}\n\n</div>", unsafe_allow_html=True)
        st.caption(f"Engine notes: {bundle.notes}")

    with col_table:
        st.subheader(f"📅 Next {horizon}-Trading-Day Projections")
        forecast_df = pd.DataFrame(
            {
                "Trading Date": bundle.future_dates.strftime("%Y-%m-%d"),
                f"Forecast ({meta.currency})": bundle.future_prices,
                "80% Low": bundle.ci_80_low,
                "80% High": bundle.ci_80_high,
                "95% Low": bundle.ci_95_low,
                "95% High": bundle.ci_95_high,
                "Move vs Spot (%)": ((bundle.future_prices / latest_close) - 1.0) * 100.0,
            }
        )
        st.dataframe(
            forecast_df.style.format(
                {
                    f"Forecast ({meta.currency})": "{:,.2f}",
                    "80% Low": "{:,.2f}",
                    "80% High": "{:,.2f}",
                    "95% Low": "{:,.2f}",
                    "95% High": "{:,.2f}",
                    "Move vs Spot (%)": "{:+.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
            height=290,
        )
        st.download_button(
            "⬇️ Download Forecast CSV",
            data=forecast_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{meta.symbol}_{horizon}d_forecast.csv",
            mime="text/csv",
            width="stretch",
        )

with tab_validation:
    st.markdown(
        "Chronological out-of-sample evaluation (**zero test-set scaler leakage**). "
        "Every model is benchmarked against a **Naive Random-Walk Baseline** (`tomorrow = today`)."
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Model RMSE", f"{csym}{metrics.rmse:.2f}", f"Naive: {csym}{metrics.naive_rmse:.2f}")
    m2.metric("Skill vs. Naive", f"{metrics.skill_vs_naive_pct:+.2f}%", "Positive beats persistence")
    m3.metric("MAE", f"{csym}{metrics.mae:.2f}", f"Naive: {csym}{metrics.naive_mae:.2f}")
    m4.metric("MAPE", f"{metrics.mape:.2f}%", f"R²: {metrics.r2:.3f}")
    m5.metric("Direction Accuracy", f"{metrics.directional_accuracy:.1f}%", f"{len(bundle.test_dates)} test days")

    st.plotly_chart(build_validation_chart(bundle, currency_symbol=csym), width="stretch")

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        if bundle.feature_importance is not None and not bundle.feature_importance.empty:
            st.plotly_chart(build_feature_importance_chart(bundle.feature_importance), width="stretch")
        elif bundle.training_loss_history:
            loss_fig = go.Figure(
                go.Scatter(
                    x=list(range(1, len(bundle.training_loss_history) + 1)),
                    y=bundle.training_loss_history,
                    mode="lines+markers",
                    line=dict(color="#A855F7", width=2.5),
                    name="Training Huber Loss",
                )
            )
            loss_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.55)",
                title="PyTorch LSTM Training Loss Convergence",
                xaxis_title="Epoch",
                yaxis_title="Huber Loss",
                height=380,
            )
            st.plotly_chart(loss_fig, width="stretch")
        else:
            st.info("Feature importance is available for LightGBM and Hybrid Ensemble models.")

    with c_right:
        st.subheader("🧪 Walk-Forward Methodology")
        st.markdown(
            f"""
            - **Strict Temporal Split:** First **{train_pct}%** of valid samples used for fitting;
              remaining **{100 - train_pct}%** held strictly out-of-sample with a **{horizon}-day embargo gap**.
            - **Stationary Targets:** Predicts direct multi-horizon cumulative log-returns instead of raw price levels,
              preventing scale breakdowns on all-time highs or different stock prices.
            - **Empirical Uncertainty Cones:** 80% and 95% bands are calibrated from out-of-sample residual dispersion at each horizon step.
            """
        )

with tab_technicals:
    latest_row = feat_df.iloc[-1]
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Trend Regime", signal.trend_regime, f"vs SMA50: {latest_row['price_to_sma50'] * 100:+.2f}%")
    t2.metric("RSI (14)", f"{latest_row['rsi_14']:.1f}", "Overbought >70 | Oversold <30")
    t3.metric("Bollinger %B", f"{latest_row['bb_pct'] * 100:.1f}%", f"Width: {latest_row['bb_width'] * 100:.1f}%")
    t4.metric("Volume Ratio (20D)", f"{latest_row['volume_ratio_20']:.2f}x", f"ATR%: {latest_row['atr_pct'] * 100:.2f}%")

    st.plotly_chart(build_technical_chart(feat_df), width="stretch")

with tab_backtest:
    st.markdown(
        f"Simulated **causal Long/Cash strategy** on the out-of-sample test period "
        f"({tx_cost_bps} bps transaction cost per trade, entry threshold {signal_threshold_pct:.2f}%)."
    )
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("AI Strategy Return", f"{backtest.total_return_pct:+.2f}%", f"vs Buy & Hold: {backtest.excess_return_pct:+.2f}%")
    b2.metric("Buy & Hold Return", f"{backtest.buy_hold_return_pct:+.2f}%", f"Annualized: {backtest.annualized_return_pct:+.2f}%")
    b3.metric("Sharpe Ratio", f"{backtest.sharpe_ratio:.2f}", "Risk-adjusted return")
    b4.metric("Max Drawdown", f"{backtest.max_drawdown_pct:.2f}%", "Peak-to-trough")
    b5.metric("Active Win Rate", f"{backtest.win_rate_pct:.1f}%", f"{backtest.num_trades} trades")

    st.plotly_chart(build_backtest_chart(backtest), width="stretch")
    st.download_button(
        "⬇️ Download Backtest Equity Curve CSV",
        data=backtest.equity_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{meta.symbol}_backtest.csv",
        mime="text/csv",
    )

with tab_screener:
    st.subheader("🔎 Multi-Stock AI Opportunity Scanner")
    st.markdown("Compare multiple tickers side-by-side using the fast LightGBM Multi-Horizon engine.")
    default_watchlist = ", ".join(MARKET_PRESETS.get(category, MARKET_PRESETS["US Mega-Cap Tech"])[:5])
    watchlist_raw = st.text_input("Tickers (comma-separated)", value=default_watchlist)

    if st.button("🚀 Scan Watchlist", type="primary"):
        tickers = [t.strip().upper() for t in watchlist_raw.split(",") if t.strip()]
        if not tickers:
            st.warning("Enter at least one ticker symbol.")
        else:
            rows = []
            prog = st.progress(0.0, text="Scanning instruments...")
            for idx, sym in enumerate(tickers):
                try:
                    w_df, w_meta, _, _, w_bundle, w_metrics, _, w_sig = cached_analysis(
                        symbol=sym,
                        start_str=start_date.isoformat(),
                        end_str=end_date.isoformat(),
                        horizon=horizon,
                        train_ratio=train_pct / 100.0,
                        model_choice="LightGBM Multi-Horizon",
                        tx_cost_bps=float(tx_cost_bps),
                        signal_threshold_pct=float(signal_threshold_pct),
                    )
                    spot = float(w_df["Close"].iloc[-1])
                    rows.append(
                        {
                            "Ticker": sym,
                            "Name": w_meta.short_name,
                            "Spot Price": f"{w_meta.currency_symbol}{spot:,.2f}",
                            f"{horizon}D Forecast %": w_sig.expected_return_pct,
                            "Conviction": w_sig.conviction_score,
                            "Signal": w_sig.action,
                            "RSI(14)": w_sig.rsi_value,
                            "Volatility %": w_sig.volatility_pct,
                            "Hit Rate %": w_metrics.directional_accuracy,
                        }
                    )
                except Exception as err:
                    rows.append({"Ticker": sym, "Name": f"Error: {err}", "Conviction": 0})
                prog.progress((idx + 1) / len(tickers), text=f"Scanned {sym} ({idx + 1}/{len(tickers)})")
            prog.empty()

            scan_df = pd.DataFrame(rows).sort_values("Conviction", ascending=False)
            st.dataframe(
                scan_df.style.format(
                    {
                        f"{horizon}D Forecast %": "{:+.2f}%",
                        "RSI(14)": "{:.1f}",
                        "Volatility %": "{:.1f}%",
                        "Hit Rate %": "{:.1f}%",
                    },
                    na_rep="-",
                ),
                width="stretch",
                hide_index=True,
            )
