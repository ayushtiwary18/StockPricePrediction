"""Multi-factor signal scoring and plain-English market insight engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TradingSignalReport:
    """Transparent composite signal combining ML forecast and technical regime."""

    action: str
    sentiment: str  # "bullish" | "neutral" | "bearish"
    conviction_score: int  # 0..100
    expected_return_pct: float
    rsi_value: float
    volatility_pct: float
    trend_regime: str
    drivers: list[str]


def generate_signal_report(
    feat_df: pd.DataFrame,
    forecast_prices: np.ndarray,
    current_price: float,
    directional_accuracy: float,
) -> TradingSignalReport:
    """Build a multi-factor conviction score (0-100) with plain-English drivers."""
    latest = feat_df.iloc[-1]
    horizon_target = float(forecast_prices[-1])
    expected_return_pct = ((horizon_target / current_price) - 1.0) * 100.0

    rsi = float(latest.get("rsi_14", 50.0))
    sma20 = float(latest.get("sma_20", current_price))
    sma50 = float(latest.get("sma_50", current_price))
    macd_hist = float(latest.get("macd_hist", 0.0))
    vol_20 = float(latest.get("volatility_20", 0.20)) * 100.0
    vol_ratio = float(latest.get("volume_ratio_20", 1.0))

    score = 50.0
    drivers: list[str] = []

    # 1. ML multi-horizon expected return contribution (-25 to +25)
    forecast_pts = float(np.clip(expected_return_pct * 4.0, -25.0, 25.0))
    score += forecast_pts
    horizon_len = len(forecast_prices)
    if expected_return_pct >= 1.0:
        drivers.append(f"ML forecast projects +{expected_return_pct:.2f}% upside over the next {horizon_len} trading days.")
    elif expected_return_pct <= -1.0:
        drivers.append(f"ML forecast projects {expected_return_pct:.2f}% downside over the next {horizon_len} trading days.")
    else:
        drivers.append(f"ML forecast is relatively flat ({expected_return_pct:+.2f}%) over the next {horizon_len} trading days.")

    # 2. Moving average trend alignment (-15 to +15)
    if current_price > sma20 > sma50:
        score += 14.0
        trend_regime = "Strong Uptrend"
        drivers.append("Price is trading above both SMA20 and SMA50 (bullish trend alignment).")
    elif current_price > sma50:
        score += 7.0
        trend_regime = "Moderate Uptrend"
        drivers.append("Price holds above SMA50, signaling constructive medium-term support.")
    elif current_price < sma20 < sma50:
        score -= 14.0
        trend_regime = "Downtrend"
        drivers.append("Price sits below both SMA20 and SMA50 (bearish trend pressure).")
    else:
        score -= 4.0
        trend_regime = "Consolidating"
        drivers.append("Moving averages show mixed / range-bound price action.")

    # 3. RSI + MACD momentum (-12 to +12)
    if rsi < 32.0:
        score += 8.0
        drivers.append(f"RSI(14) is oversold at {rsi:.1f}, suggesting mean-reversion bounce potential.")
    elif rsi > 72.0:
        score -= 8.0
        drivers.append(f"RSI(14) is overbought at {rsi:.1f}, increasing near-term pullback risk.")
    else:
        drivers.append(f"RSI(14) is balanced at {rsi:.1f} (neutral momentum zone).")

    if macd_hist > 0:
        score += 5.0
        drivers.append("MACD histogram is positive, indicating strengthening upward momentum.")
    elif macd_hist < 0:
        score -= 5.0
        drivers.append("MACD histogram is negative, indicating waning short-term momentum.")

    # 4. Volume & Volatility context
    if vol_ratio >= 1.3:
        drivers.append(f"Recent trading volume is {vol_ratio:.2f}x the 20-day average, confirming active participation.")
    if vol_20 >= 40.0:
        score -= 4.0
        drivers.append(f"Annualized volatility is elevated ({vol_20:.1f}%), widening forecast uncertainty.")

    # Dampen conviction slightly toward 50 if out-of-sample directional accuracy is weak
    reliability_weight = float(np.clip((directional_accuracy - 40.0) / 20.0, 0.5, 1.0))
    calibrated_score = int(np.clip(round(50.0 + (score - 50.0) * reliability_weight), 5, 95))

    if calibrated_score >= 68:
        action, sentiment = "STRONG BUY", "bullish"
    elif calibrated_score >= 57:
        action, sentiment = "BUY", "bullish"
    elif calibrated_score >= 44:
        action, sentiment = "HOLD / NEUTRAL", "neutral"
    elif calibrated_score >= 32:
        action, sentiment = "SELL", "bearish"
    else:
        action, sentiment = "STRONG SELL", "bearish"

    return TradingSignalReport(
        action=action,
        sentiment=sentiment,
        conviction_score=calibrated_score,
        expected_return_pct=expected_return_pct,
        rsi_value=rsi,
        volatility_pct=vol_20,
        trend_regime=trend_regime,
        drivers=drivers,
    )


@dataclass(frozen=True)
class ConsumerForecastSummary:
    """Plain-English summary designed for everyday users with zero technical jargon."""

    outlook_label: str  # "Likely to Rise" | "Likely Steady" | "Likely to Dip"
    sentiment: str  # "bullish" | "neutral" | "bearish"
    confidence_label: str  # "High" | "Moderate" | "Cautious"
    expected_return_pct: float
    headline: str
    reasons: list[str]


def generate_consumer_summary(
    feat_df: pd.DataFrame,
    forecast_prices: np.ndarray,
    current_price: float,
    directional_accuracy: float,
) -> ConsumerForecastSummary:
    """Translate model outputs and price behavior into everyday language."""
    latest = feat_df.iloc[-1]
    horizon_days = len(forecast_prices)
    target_price = float(forecast_prices[-1])
    expected_return_pct = ((target_price / current_price) - 1.0) * 100.0

    sma20 = float(latest.get("sma_20", current_price))
    sma50 = float(latest.get("sma_50", current_price))
    rsi = float(latest.get("rsi_14", 50.0))
    vol_20 = float(latest.get("volatility_20", 0.20)) * 100.0
    vol_ratio = float(latest.get("volume_ratio_20", 1.0))

    if expected_return_pct >= 1.2:
        outlook_label = "Likely to Rise"
        sentiment = "bullish"
        headline = f"The stock is projected to climb roughly {expected_return_pct:+.1f}% over the next {horizon_days} market days."
    elif expected_return_pct <= -1.2:
        outlook_label = "Likely to Dip"
        sentiment = "bearish"
        headline = f"The stock is projected to slip roughly {expected_return_pct:+.1f}% over the next {horizon_days} market days."
    else:
        outlook_label = "Likely Steady"
        sentiment = "neutral"
        headline = f"The stock is projected to stay fairly steady ({expected_return_pct:+.1f}%) over the next {horizon_days} market days."

    if directional_accuracy >= 56.0 and vol_20 < 30.0:
        confidence_label = "High"
    elif directional_accuracy >= 50.0 and vol_20 < 45.0:
        confidence_label = "Moderate"
    else:
        confidence_label = "Cautious"

    reasons: list[str] = []

    if current_price > sma20 and current_price > sma50:
        reasons.append("The stock has been trending steadily upward over both recent weeks and the last couple of months.")
    elif current_price < sma20 and current_price < sma50:
        reasons.append("The stock has been drifting downward recently compared to its past 1–2 month average.")
    else:
        reasons.append("Prices have been moving sideways recently without a strong upward or downward streak.")

    if rsi > 70.0:
        reasons.append("After a fast recent run-up, the stock looks a bit heated and could pause or cool off.")
    elif rsi < 30.0:
        reasons.append("After a sharp recent drop, the stock looks oversold and may be due for a bounce.")
    else:
        reasons.append("Recent buying and selling pressure looks balanced, with no extreme spikes.")

    if vol_20 >= 38.0:
        reasons.append("Daily price swings have been wider than usual lately, so the expected price range is broader.")
    elif vol_20 <= 20.0:
        reasons.append("Daily price movements have been relatively calm, keeping the expected range tighter.")

    if vol_ratio >= 1.3:
        reasons.append("More shares than usual are trading hands right now, showing strong market attention.")

    return ConsumerForecastSummary(
        outlook_label=outlook_label,
        sentiment=sentiment,
        confidence_label=confidence_label,
        expected_return_pct=expected_return_pct,
        headline=headline,
        reasons=reasons,
    )
