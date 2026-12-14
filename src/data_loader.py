"""Market data retrieval, validation, and ticker metadata utilities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

import pandas as pd
import yfinance as yf

from src.config import CURRENCY_SYMBOLS, DEFAULT_FEATURE_CONFIG


@dataclass(frozen=True)
class TickerMetadata:
    """Normalized metadata for a financial instrument."""

    symbol: str
    short_name: str
    currency: str
    currency_symbol: str
    sector: str
    exchange: str
    market_cap: Optional[float]
    fifty_two_week_high: Optional[float]
    fifty_two_week_low: Optional[float]


def get_currency_symbol(currency_code: Optional[str]) -> str:
    """Map an ISO currency code to a display symbol."""
    if not currency_code:
        return "$"
    code = currency_code.upper().strip()
    return CURRENCY_SYMBOLS.get(code, f"{code} ")


def _flatten_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output to single-level OHLCV columns."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def load_market_data(
    symbol: str,
    start_date: Optional[date | datetime | str] = None,
    end_date: Optional[date | datetime | str] = None,
    min_rows: int = DEFAULT_FEATURE_CONFIG.min_history_rows,
    period: Optional[str] = None,
) -> pd.DataFrame:
    """Download and validate daily OHLCV market data for a ticker.

    Raises ValueError with an actionable message if data is empty, malformed,
    or too short for feature engineering and model training.
    """
    clean_symbol = symbol.strip().upper()
    if not clean_symbol:
        raise ValueError("Please enter a valid ticker symbol (e.g., AAPL, NVDA, INFY.NS).")

    if period is not None:
        df = yf.Ticker(clean_symbol).history(
            period=period,
            interval="1d",
            auto_adjust=True,
        )
        if df is None or df.empty:
            df = yf.download(
                clean_symbol,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )
        range_desc = f"period='{period}'"
    else:
        if start_date is None or end_date is None:
            raise ValueError("Provide either period or both start_date and end_date.")
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        if start_ts >= end_ts:
            raise ValueError("Start date must be earlier than end date.")

        # yfinance end parameter is exclusive; add 1 day so selected end date is included.
        dl_end = (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        dl_start = start_ts.strftime("%Y-%m-%d")
        range_desc = f"between {dl_start} and {end_ts.strftime('%Y-%m-%d')}"

        df = yf.download(
            clean_symbol,
            start=dl_start,
            end=dl_end,
            interval="1d",
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )

        # Fallback to Ticker.history if yf.download experiences a transient session/crumb failure
        if df is None or df.empty:
            df = yf.Ticker(clean_symbol).history(
                start=dl_start,
                end=dl_end,
                interval="1d",
                auto_adjust=True,
            )

        # Final fallback using server-relative period when date bounds hit Yahoo clock drift
        if df is None or df.empty:
            hist = yf.Ticker(clean_symbol).history(period="5y", interval="1d", auto_adjust=True)
            if hist is not None and not hist.empty:
                hist_idx = pd.to_datetime(hist.index)
                if getattr(hist_idx, "tz", None) is not None:
                    hist_idx = hist_idx.tz_localize(None)
                hist.index = hist_idx
                df = hist.loc[(hist.index >= start_ts) & (hist.index <= end_ts)]

    if df is None or df.empty:
        raise ValueError(
            f"No market data returned for '{clean_symbol}' ({range_desc}). "
            "Check the ticker symbol (use suffixes like .NS for NSE stocks) or widen the date range."
        )

    df = _flatten_ohlcv_columns(df)
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Downloaded data is missing required columns: {missing}")

    df = df[required_cols].copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Coerce numeric types and drop corrupted rows
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
    df = df[df["Close"] > 0]

    if len(df) < min_rows:
        raise ValueError(
            f"Only {len(df)} valid trading days found for '{clean_symbol}'. "
            f"At least {min_rows} trading days (~7 months) are required for reliable indicators and walk-forward evaluation."
        )

    return df


def fetch_ticker_metadata(symbol: str, df: Optional[pd.DataFrame] = None) -> TickerMetadata:
    """Fetch company/currency metadata gracefully with fallbacks."""
    clean_symbol = symbol.strip().upper()
    short_name = clean_symbol
    currency = "INR" if clean_symbol.endswith((".NS", ".BO")) else "USD"
    sector = "Market Instrument"
    exchange = "NSE" if clean_symbol.endswith(".NS") else "BSE" if clean_symbol.endswith(".BO") else "Global"
    market_cap: Optional[float] = None
    high_52w: Optional[float] = None
    low_52w: Optional[float] = None

    try:
        ticker = yf.Ticker(clean_symbol)
        fast = getattr(ticker, "fast_info", None)
        if fast is not None:
            currency = fast.get("currency") or currency
            market_cap = fast.get("marketCap")
            high_52w = fast.get("yearHigh")
            low_52w = fast.get("yearLow")
            exchange = fast.get("exchange") or exchange

        # Light info lookup for display name & sector; ignore if unavailable/throttled
        info = getattr(ticker, "info", {}) or {}
        short_name = info.get("shortName") or info.get("longName") or short_name
        sector = info.get("sector") or info.get("quoteType") or sector
        currency = info.get("currency") or currency
    except Exception:
        pass

    if df is not None and not df.empty:
        recent = df.tail(252)
        if high_52w is None:
            high_52w = float(recent["High"].max())
        if low_52w is None:
            low_52w = float(recent["Low"].min())

    return TickerMetadata(
        symbol=clean_symbol,
        short_name=short_name,
        currency=currency,
        currency_symbol=get_currency_symbol(currency),
        sector=sector,
        exchange=exchange,
        market_cap=float(market_cap) if market_cap is not None else None,
        fifty_two_week_high=float(high_52w) if high_52w is not None else None,
        fifty_two_week_low=float(low_52w) if low_52w is not None else None,
    )
