"""Simple, everyday Stock Price Forecast App powered by QuantPulse AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_recent_accuracy_chart, build_simple_forecast_chart
from src.config import DEFAULT_FEATURE_CONFIG, POPULAR_STOCKS
from src.data_loader import fetch_ticker_metadata, load_market_data
from src.evaluation import compute_regression_metrics
from src.features import build_supervised_dataset, compute_technical_indicators
from src.models import run_forecast_pipeline
from src.signals import generate_consumer_summary

st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, friendly FinTech styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.2rem; max-width: 1180px; }
        .hero-card {
            background: linear-gradient(135deg, rgba(56,189,248,0.12) 0%, rgba(168,85,247,0.12) 100%);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.1rem;
        }
        .hero-title { font-size: 1.6rem; font-weight: 700; margin: 0; color: #F9FAFB; }
        .hero-headline { font-size: 1rem; color: #CBD5E1; margin-top: 0.35rem; margin-bottom: 0; }
        .outlook-pill {
            display: inline-block;
            padding: 0.35rem 0.95rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.92rem;
        }
        .pill-bullish { background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(16,185,129,0.45); }
        .pill-neutral { background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245,158,11,0.45); }
        .pill-bearish { background: rgba(244, 63, 94, 0.18); color: #FB7185; border: 1px solid rgba(244,63,94,0.45); }
        .friendly-card {
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            height: 100%;
        }
        div[data-testid="stMetric"] {
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 0.85rem 1.05rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=3600, show_spinner=False)
def run_simple_forecast(symbol: str, horizon: int):
    """Fetch 5 years of history automatically and generate an everyday forecast."""
    df = load_market_data(symbol, period="5y")
    meta = fetch_ticker_metadata(symbol, df=df)
    feat_df = compute_technical_indicators(df, DEFAULT_FEATURE_CONFIG)
    split = build_supervised_dataset(
        feat_df,
        horizon=horizon,
        train_ratio=0.80,
        lookback=DEFAULT_FEATURE_CONFIG.lookback_window,
    )
    bundle = run_forecast_pipeline(
        "Hybrid Ensemble (LSTM + LightGBM)",
        df=df,
        split=split,
        train_ratio=0.80,
    )
    metrics = compute_regression_metrics(
        actual_next_prices=bundle.test_actual_next_prices,
        pred_next_prices=bundle.test_pred_next_prices,
        anchor_prices=bundle.test_anchor_prices,
    )
    summary = generate_consumer_summary(
        feat_df=feat_df,
        forecast_prices=bundle.future_prices,
        current_price=split.last_close,
        directional_accuracy=metrics.directional_accuracy,
    )
    return df, meta, bundle, metrics, summary


# ---------------- SIMPLE SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 📈 Stock Predictor")
    st.caption("Simple AI price estimates in plain English.")

    pick_mode = st.radio(
        "How would you like to choose?",
        ["Popular Stocks", "Type Any Symbol"],
        horizontal=True,
    )

    if pick_mode == "Popular Stocks":
        chosen_label = st.selectbox("Choose a Company or Asset", list(POPULAR_STOCKS.keys()), index=0)
        stock = POPULAR_STOCKS[chosen_label]
    else:
        stock = st.text_input(
            "Enter Stock Symbol",
            value="AAPL",
            help="Examples: AAPL (Apple), TSLA (Tesla), RELIANCE.NS (India NSE), BTC-USD (Bitcoin)",
        ).strip().upper()

    horizon = st.radio(
        "How far ahead to predict?",
        options=[7, 14, 30],
        format_func=lambda d: f"Next {d} Days",
        horizontal=True,
    )

    chart_window_label = st.radio(
        "Chart View",
        options=["3 Months", "6 Months", "1 Year"],
        index=1,
        horizontal=True,
    )
    chart_days = {"3 Months": 63, "6 Months": 126, "1 Year": 252}[chart_window_label]

    st.divider()
    st.caption(
        "ℹ️ **Note:** This app estimates future trends from historical prices. "
        "Markets can be unpredictable—use this for learning and research, not financial advice."
    )


if not stock:
    st.info("Pick a stock or type a symbol on the left to see its forecast.")
    st.stop()

try:
    with st.spinner(f"Checking latest prices and building forecast for {stock}..."):
        df, meta, bundle, metrics, summary = run_simple_forecast(stock, horizon)
except Exception as exc:
    st.error(f"We couldn't load data for **{stock}** right now.")
    st.info("Please check the spelling of the symbol (for Indian stocks, add `.NS` like `TCS.NS`) and try again.")
    with st.expander("Details"):
        st.write(str(exc))
    st.stop()

csym = meta.currency_symbol
latest_close = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2])
daily_chg = latest_close - prev_close
daily_chg_pct = (daily_chg / prev_close) * 100.0
target_price = float(bundle.future_prices[-1])
target_pct = ((target_price / latest_close) - 1.0) * 100.0
range_low = float(bundle.ci_80_low[-1])
range_high = float(bundle.ci_80_high[-1])

# ---------------- HERO SUMMARY ----------------
st.markdown(
    f"""
    <div class="hero-card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
            <div>
                <p class="hero-title">{meta.short_name} ({meta.symbol})</p>
                <p class="hero-headline">{summary.headline}</p>
            </div>
            <div>
                <span class="outlook-pill pill-{summary.sentiment}">
                    {summary.outlook_label}
                </span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
c1.metric("Price Today", f"{csym}{latest_close:,.2f}", f"{daily_chg:+.2f} ({daily_chg_pct:+.2f}%) today")
c2.metric(f"Estimated Price ({horizon} Days)", f"{csym}{target_price:,.2f}", f"{target_pct:+.2f}% expected")
c3.metric(
    "Forecast Confidence",
    summary.confidence_label,
    f"Right on direction {metrics.directional_accuracy:.0f}% recently",
)

# ---------------- CLEAN 2-TAB EXPERIENCE ----------------
tab_forecast, tab_compare = st.tabs(["📈 Price Forecast", "🔍 Compare Popular Stocks"])

with tab_forecast:
    ctrl_left, ctrl_mid, ctrl_right = st.columns([1.4, 1.2, 2.2])
    with ctrl_left:
        chart_style = st.radio(
            "Chart Style",
            options=["Smooth Line", "Detailed Candles"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with ctrl_mid:
        show_avg = st.checkbox("Show 1-Month Average", value=True)
    with ctrl_right:
        low_52w = meta.fifty_two_week_low or float(df["Low"].tail(252).min())
        high_52w = meta.fifty_two_week_high or float(df["High"].tail(252).max())
        pos_pct = 0.0
        if high_52w > low_52w:
            pos_pct = min(max((latest_close - low_52w) / (high_52w - low_52w) * 100.0, 0.0), 100.0)
        st.markdown(
            f"""
            <div style="padding-top:2px;">
                <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#94A3B8; margin-bottom:4px;">
                    <span>52W Low: <b style="color:#E2E8F0;">{csym}{low_52w:,.2f}</b></span>
                    <span>1-Year Price Range</span>
                    <span>52W High: <b style="color:#E2E8F0;">{csym}{high_52w:,.2f}</b></span>
                </div>
                <div style="position:relative; height:8px; background:rgba(148,163,184,0.22); border-radius:999px;">
                    <div style="width:{pos_pct:.1f}%; height:8px; background:linear-gradient(90deg,#38BDF8,#A855F7); border-radius:999px;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.plotly_chart(
        build_simple_forecast_chart(
            df,
            bundle,
            currency_symbol=csym,
            history_days=chart_days,
            chart_style=chart_style,
            show_trend_line=show_avg,
        ),
        width="stretch",
    )

    col_why, col_calc = st.columns([1.15, 1.0], gap="large")
    with col_why:
        st.subheader("💡 Why this outlook?")
        reasons_md = "\n".join([f"- {r}" for r in summary.reasons])
        st.markdown(f"<div class='friendly-card'>\n\n{reasons_md}\n\n</div>", unsafe_allow_html=True)

    with col_calc:
        st.subheader("🧮 Quick What-If Calculator")
        invest_amt = st.number_input(
            f"If I invest ({meta.currency})",
            min_value=10.0,
            max_value=10_000_000.0,
            value=1000.0,
            step=100.0,
        )
        shares = invest_amt / latest_close
        est_value = shares * target_price
        low_value = shares * range_low
        high_value = shares * range_high
        est_diff = est_value - invest_amt

        st.markdown(
            f"""
            <div class="friendly-card">
                <p style="margin:0; color:#94A3B8; font-size:0.9rem;">Estimated value in {horizon} market days</p>
                <p style="margin:0.25rem 0; font-size:1.6rem; font-weight:700; color:#F9FAFB;">
                    {csym}{est_value:,.2f}
                    <span style="font-size:1rem; color:{'#34D399' if est_diff >= 0 else '#FB7185'};">
                        ({est_diff:+,.2f})
                    </span>
                </p>
                <p style="margin:0.4rem 0 0 0; color:#CBD5E1; font-size:0.9rem;">
                    Likely range: <b>{csym}{low_value:,.2f}</b> to <b>{csym}{high_value:,.2f}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader(f"📅 Day-by-Day Forecast (Next {horizon} Market Days)")
    forecast_table = pd.DataFrame(
        {
            "Date": bundle.future_dates.strftime("%a, %b %d"),
            f"Expected Price ({meta.currency})": bundle.future_prices,
            "Likely Low": bundle.ci_80_low,
            "Likely High": bundle.ci_80_high,
            "Change vs Today": ((bundle.future_prices / latest_close) - 1.0) * 100.0,
        }
    )
    st.dataframe(
        forecast_table.style.format(
            {
                f"Expected Price ({meta.currency})": f"{csym}{{:,.2f}}",
                "Likely Low": f"{csym}{{:,.2f}}",
                "Likely High": f"{csym}{{:,.2f}}",
                "Change vs Today": "{:+.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "⬇️ Download Forecast (CSV)",
        data=forecast_table.to_csv(index=False).encode("utf-8"),
        file_name=f"{meta.symbol}_{horizon}d_forecast.csv",
        mime="text/csv",
    )

    with st.expander("📉 See How Accurate Past Estimates Were (Last 45 Days)"):
        st.caption(
            f"Comparison of actual daily prices vs. what the AI estimated one day ahead "
            f"(typical daily error: ~{metrics.mape:.1f}%)."
        )
        st.plotly_chart(
            build_recent_accuracy_chart(bundle, currency_symbol=csym, days=45),
            width="stretch",
        )

with tab_compare:
    st.subheader("Compare Stocks Side-by-Side")
    st.write("Pick a few popular stocks below to quickly see which ones look strongest right now.")

    compare_labels = st.multiselect(
        "Stocks to Compare",
        options=list(POPULAR_STOCKS.keys()),
        default=list(POPULAR_STOCKS.keys())[:4],
    )

    if st.button("Compare Selected Stocks", type="primary"):
        if not compare_labels:
            st.warning("Choose at least one stock to compare.")
        else:
            rows = []
            progress = st.progress(0.0, text="Checking stocks...")
            for idx, lbl in enumerate(compare_labels):
                sym = POPULAR_STOCKS[lbl]
                try:
                    c_df, c_meta, c_bundle, _, c_summary = run_simple_forecast(sym, horizon)
                    spot = float(c_df["Close"].iloc[-1])
                    est = float(c_bundle.future_prices[-1])
                    rows.append(
                        {
                            "Company": f"{c_meta.short_name} ({sym})",
                            "Price Today": f"{c_meta.currency_symbol}{spot:,.2f}",
                            f"Est. Price ({horizon}D)": f"{c_meta.currency_symbol}{est:,.2f}",
                            "Expected Move": c_summary.expected_return_pct,
                            "Outlook": c_summary.outlook_label,
                            "Confidence": c_summary.confidence_label,
                        }
                    )
                except Exception:
                    rows.append({"Company": lbl, "Outlook": "Unavailable"})
                progress.progress((idx + 1) / len(compare_labels), text=f"Checked {sym}")
            progress.empty()

            comp_df = pd.DataFrame(rows)
            st.dataframe(
                comp_df.style.format({"Expected Move": "{:+.2f}%"}, na_rep="-"),
                width="stretch",
                hide_index=True,
            )
