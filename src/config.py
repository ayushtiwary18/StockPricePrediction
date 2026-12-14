"""Central configuration for market presets, features, and model defaults."""

from dataclasses import dataclass

POPULAR_STOCKS: dict[str, str] = {
    "Apple (AAPL)": "AAPL",
    "Google (GOOG)": "GOOG",
    "Microsoft (MSFT)": "MSFT",
    "NVIDIA (NVDA)": "NVDA",
    "Tesla (TSLA)": "TSLA",
    "Amazon (AMZN)": "AMZN",
    "Meta (META)": "META",
    "Netflix (NFLX)": "NFLX",
    "Reliance Industries (RELIANCE.NS)": "RELIANCE.NS",
    "TCS (TCS.NS)": "TCS.NS",
    "Infosys (INFY.NS)": "INFY.NS",
    "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
    "S&P 500 ETF (SPY)": "SPY",
    "Bitcoin (BTC-USD)": "BTC-USD",
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CAD": "C$",
    "AUD": "A$",
    "HKD": "HK$",
    "CHF": "CHF ",
}

MODEL_OPTIONS: list[str] = [
    "Hybrid Ensemble (LSTM + LightGBM)",
    "LightGBM Multi-Horizon",
    "PyTorch Sequence LSTM",
]


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for technical indicators and sequence lookback."""

    lookback_window: int = 30
    rsi_period: int = 14
    atr_period: int = 14
    bb_period: int = 20
    vol_window: int = 20
    min_history_rows: int = 140


DEFAULT_FEATURE_CONFIG = FeatureConfig()
