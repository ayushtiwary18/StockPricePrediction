"""Quantitative technical indicator and leakage-free supervised dataset builders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.config import DEFAULT_FEATURE_CONFIG, FeatureConfig

MODEL_FEATURE_COLUMNS: list[str] = [
    "log_ret_1",
    "ret_5",
    "ret_10",
    "ret_20",
    "price_to_sma20",
    "price_to_sma50",
    "sma20_to_sma50",
    "ema12_to_ema26",
    "rsi_14",
    "macd_norm",
    "macd_hist_norm",
    "bb_pct",
    "bb_width",
    "atr_pct",
    "volatility_20",
    "hl_range_pct",
    "oc_return",
    "volume_ratio_20",
    "obv_roc_10",
    "dow_sin",
    "dow_cos",
]


@dataclass
class SupervisedSplit:
    """Chronologically split, leakage-free training and evaluation dataset."""

    feature_names: list[str]
    horizon: int
    lookback: int
    scaler: RobustScaler
    # Tabular matrices for gradient boosting (n_samples, n_features)
    X_train_tab: np.ndarray
    X_test_tab: np.ndarray
    # Sequence tensors for LSTM (n_samples, lookback, n_features)
    X_train_seq: np.ndarray
    X_test_seq: np.ndarray
    # Direct multi-horizon log-return targets (n_samples, horizon)
    Y_train: np.ndarray
    Y_test: np.ndarray
    # Reference dates and close prices aligned with each sample row t
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    train_close: np.ndarray
    test_close: np.ndarray
    # Unscaled latest window and tabular row for forward forecasting beyond last date
    latest_tab_scaled: np.ndarray
    latest_seq_scaled: np.ndarray
    last_close: float
    last_date: pd.Timestamp


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index bounded in [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0, RSI is 100; when both are 0, neutral 50
    rsi = rsi.where(avg_loss > 0, np.where(avg_gain > 0, 100.0, 50.0))
    return rsi


def compute_technical_indicators(
    df: pd.DataFrame,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
) -> pd.DataFrame:
    """Compute chart indicators and stationary model features without future leakage."""
    feat = df.copy()
    close = feat["Close"]
    high = feat["High"]
    low = feat["Low"]
    open_p = feat["Open"]
    volume = feat["Volume"]

    # Trend moving averages (used for both UI charts and normalized ratios)
    feat["sma_20"] = close.rolling(20).mean()
    feat["sma_50"] = close.rolling(50).mean()
    feat["sma_200"] = close.rolling(200).mean()
    feat["ema_12"] = close.ewm(span=12, adjust=False).mean()
    feat["ema_26"] = close.ewm(span=26, adjust=False).mean()

    # Stationary multi-horizon returns
    feat["log_ret_1"] = np.log(close / close.shift(1))
    feat["ret_5"] = close.pct_change(5)
    feat["ret_10"] = close.pct_change(10)
    feat["ret_20"] = close.pct_change(20)

    # Trend ratios
    feat["price_to_sma20"] = (close / feat["sma_20"]) - 1.0
    feat["price_to_sma50"] = (close / feat["sma_50"]) - 1.0
    feat["sma20_to_sma50"] = (feat["sma_20"] / feat["sma_50"]) - 1.0
    feat["ema12_to_ema26"] = (feat["ema_12"] / feat["ema_26"]) - 1.0

    # Momentum indicators
    feat["rsi_14"] = compute_rsi(close, period=config.rsi_period)
    feat["macd"] = feat["ema_12"] - feat["ema_26"]
    feat["macd_signal"] = feat["macd"].ewm(span=9, adjust=False).mean()
    feat["macd_hist"] = feat["macd"] - feat["macd_signal"]
    feat["macd_norm"] = feat["macd"] / close
    feat["macd_hist_norm"] = feat["macd_hist"] / close

    # Bollinger Bands
    bb_std = close.rolling(config.bb_period).std()
    feat["bb_upper"] = feat["sma_20"] + 2.0 * bb_std
    feat["bb_lower"] = feat["sma_20"] - 2.0 * bb_std
    bb_span = (feat["bb_upper"] - feat["bb_lower"]).replace(0.0, np.nan)
    feat["bb_pct"] = ((close - feat["bb_lower"]) / bb_span).fillna(0.5)
    feat["bb_width"] = (bb_span / feat["sma_20"]).fillna(0.0)

    # Volatility & True Range
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    feat["atr_14"] = tr.rolling(config.atr_period).mean()
    feat["atr_pct"] = feat["atr_14"] / close
    feat["volatility_20"] = feat["log_ret_1"].rolling(config.vol_window).std() * np.sqrt(252.0)

    # Intraday structure
    feat["hl_range_pct"] = (high - low) / close
    feat["oc_return"] = (close - open_p) / open_p.replace(0.0, np.nan)

    # Volume features (safe when volume is 0 for some indices/FX)
    vol_ma20 = volume.rolling(20).mean().replace(0.0, np.nan)
    feat["volume_ratio_20"] = (volume / vol_ma20).fillna(1.0).clip(0.0, 10.0)

    obv_direction = np.sign(close.diff().fillna(0.0))
    obv = (obv_direction * volume).cumsum()
    obv_scale = (volume.rolling(10).sum().replace(0.0, np.nan))
    feat["obv_roc_10"] = ((obv - obv.shift(10)) / obv_scale).fillna(0.0).clip(-5.0, 5.0)

    # Calendar cyclicality
    dow = feat.index.dayofweek.to_numpy()
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

    return feat


def build_supervised_dataset(
    feat_df: pd.DataFrame,
    horizon: int = 7,
    train_ratio: float = 0.8,
    lookback: int = DEFAULT_FEATURE_CONFIG.lookback_window,
) -> SupervisedSplit:
    """Create chronologically split tabular & sequence tensors with zero data leakage.

    Targets Y[i, h] = log(Close[i + h + 1] / Close[i]) for h = 0..horizon-1.
    """
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1 day.")
    if not 0.5 <= train_ratio <= 0.9:
        raise ValueError("Train ratio must be between 0.50 and 0.90.")

    clean_df = feat_df.dropna(subset=MODEL_FEATURE_COLUMNS + ["Close"]).copy()
    if len(clean_df) < lookback + horizon + 40:
        raise ValueError(
            f"Not enough valid feature rows ({len(clean_df)}) for lookback={lookback} and horizon={horizon}. "
            "Please select a wider historical date range."
        )

    X_raw = clean_df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    close_arr = clean_df["Close"].to_numpy(dtype=np.float64)
    dates_idx = clean_df.index

    # Valid sample anchor indices t range from (lookback - 1) to (len(clean_df) - horizon - 1)
    start_idx = lookback - 1
    end_idx = len(clean_df) - horizon  # exclusive
    sample_indices = np.arange(start_idx, end_idx)
    n_samples = len(sample_indices)

    split_pos = int(n_samples * train_ratio)
    # Leave a `horizon` embargo gap between train and test so train targets never overlap test period
    train_end_pos = max(20, split_pos - horizon)
    if n_samples - split_pos < 15:
        raise ValueError("Test split has too few samples. Use a wider date range or lower train split.")

    # Fit scaler strictly on training feature rows (up to the last train anchor index)
    last_train_row = sample_indices[train_end_pos - 1]
    scaler = RobustScaler()
    scaler.fit(X_raw[: last_train_row + 1])

    X_scaled = scaler.transform(X_raw).astype(np.float32)
    X_scaled = np.clip(X_scaled, -8.0, 8.0)

    def _assemble(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
        anchors = sample_indices[positions]
        tab = X_scaled[anchors]
        seq = np.stack([X_scaled[a - lookback + 1 : a + 1] for a in anchors], axis=0)
        targets = np.stack(
            [np.log(close_arr[a + 1 : a + horizon + 1] / close_arr[a]) for a in anchors],
            axis=0,
        ).astype(np.float32)
        d_idx = dates_idx[anchors]
        c_arr = close_arr[anchors]
        return tab, seq, targets, d_idx, c_arr

    train_positions = np.arange(0, train_end_pos)
    test_positions = np.arange(split_pos, n_samples)

    X_train_tab, X_train_seq, Y_train, train_dates, train_close = _assemble(train_positions)
    X_test_tab, X_test_seq, Y_test, test_dates, test_close = _assemble(test_positions)

    latest_tab_scaled = X_scaled[-1:].copy()
    latest_seq_scaled = X_scaled[-lookback:][np.newaxis, ...].copy()

    return SupervisedSplit(
        feature_names=list(MODEL_FEATURE_COLUMNS),
        horizon=horizon,
        lookback=lookback,
        scaler=scaler,
        X_train_tab=X_train_tab,
        X_test_tab=X_test_tab,
        X_train_seq=X_train_seq,
        X_test_seq=X_test_seq,
        Y_train=Y_train,
        Y_test=Y_test,
        train_dates=train_dates,
        test_dates=test_dates,
        train_close=train_close,
        test_close=test_close,
        latest_tab_scaled=latest_tab_scaled,
        latest_seq_scaled=latest_seq_scaled,
        last_close=float(close_arr[-1]),
        last_date=pd.Timestamp(dates_idx[-1]),
    )
