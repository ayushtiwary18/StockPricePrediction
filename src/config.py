"""Central configuration for market presets, features, and model defaults."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = BASE_DIR / "models"
LEGACY_KERAS_MODEL = MODELS_DIR / "legacy_lstm.keras"

MARKET_PRESETS: dict[str, list[str]] = {
    "US Mega-Cap Tech": ["AAPL", "MSFT", "GOOG", "NVDA", "AMZN", "META", "TSLA", "NFLX"],
    "India (NSE Blue-Chips)": ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "TATAMOTORS.NS"],
    "Global ETFs & Indices": ["SPY", "QQQ", "DIA", "IWM", "GLD", "^NSEI", "^GSPC"],
    "Crypto & Fintech": ["BTC-USD", "ETH-USD", "COIN", "SQ", "PYPL"],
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
    "Legacy Pretrained Keras LSTM",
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
