"""Multi-model forecasting engine (LightGBM, PyTorch LSTM, Hybrid Ensemble, Legacy Keras)."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import LEGACY_KERAS_MODEL
from src.features import SupervisedSplit


@dataclass
class ForecastBundle:
    """Unified forecast, out-of-sample validation, and uncertainty output."""

    model_name: str
    test_dates: pd.DatetimeIndex
    test_anchor_prices: np.ndarray
    test_actual_next_prices: np.ndarray
    test_pred_next_prices: np.ndarray
    future_dates: pd.DatetimeIndex
    future_prices: np.ndarray
    ci_80_low: np.ndarray
    ci_80_high: np.ndarray
    ci_95_low: np.ndarray
    ci_95_high: np.ndarray
    feature_importance: Optional[pd.DataFrame] = None
    training_loss_history: Optional[list[float]] = None
    notes: str = ""


class _SequenceLSTMNet(nn.Module):
    """Multi-horizon PyTorch LSTM predicting cumulative log-returns."""

    def __init__(self, n_features: int, horizon: int, hidden_size: int = 48) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(last_hidden)


def _train_lightgbm(split: SupervisedSplit) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Train a multi-output LightGBM regressor on stationary technical features."""
    base_estimator = LGBMRegressor(
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=23,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        min_child_samples=15,
        reg_alpha=0.1,
        reg_lambda=0.5,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )
    model = MultiOutputRegressor(base_estimator)
    model.fit(split.X_train_tab, split.Y_train)

    test_pred_logret = model.predict(split.X_test_tab)
    future_pred_logret = model.predict(split.latest_tab_scaled)[0]

    importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    total_imp = float(np.sum(importances)) or 1.0
    imp_df = (
        pd.DataFrame(
            {
                "Feature": split.feature_names,
                "Importance": (importances / total_imp) * 100.0,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return test_pred_logret, future_pred_logret, imp_df


def _train_pytorch_lstm(
    split: SupervisedSplit,
    epochs: int = 24,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train a PyTorch LSTM with chronological validation early stopping."""
    torch.manual_seed(42)
    np.random.seed(42)

    X_seq = split.X_train_seq
    Y_seq = split.Y_train

    val_size = max(10, int(len(X_seq) * 0.15))
    train_size = len(X_seq) - val_size
    if train_size < 16:
        train_size = len(X_seq)
        val_size = 0

    X_tr = torch.tensor(X_seq[:train_size], dtype=torch.float32)
    Y_tr = torch.tensor(Y_seq[:train_size], dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=False)

    has_val = val_size > 0
    if has_val:
        X_val = torch.tensor(X_seq[train_size:], dtype=torch.float32)
        Y_val = torch.tensor(Y_seq[train_size:], dtype=torch.float32)

    net = _SequenceLSTMNet(
        n_features=split.X_train_seq.shape[2],
        horizon=split.horizon,
    )
    criterion = nn.HuberLoss(delta=0.03)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    patience = 5
    stale_epochs = 0
    loss_history: list[float] = []

    for _ in range(epochs):
        net.train()
        batch_losses: list[float] = []
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = net(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        epoch_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
        loss_history.append(epoch_loss)

        if has_val:
            net.eval()
            with torch.no_grad():
                val_loss = float(criterion(net(X_val), Y_val).item())
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        else:
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        test_pred_logret = net(torch.tensor(split.X_test_seq, dtype=torch.float32)).numpy()
        future_pred_logret = net(torch.tensor(split.latest_seq_scaled, dtype=torch.float32)).numpy()[0]

    return test_pred_logret, future_pred_logret, loss_history


def _build_logret_forecast_bundle(
    model_name: str,
    split: SupervisedSplit,
    test_pred_logret: np.ndarray,
    future_pred_logret: np.ndarray,
    feature_importance: Optional[pd.DataFrame] = None,
    loss_history: Optional[list[float]] = None,
    notes: str = "",
) -> ForecastBundle:
    """Convert cumulative log-return predictions into prices and empirical confidence bands."""
    # Clip extreme outlier log-returns to keep projections physically plausible
    test_lr = np.clip(test_pred_logret, -0.5, 0.5)
    future_lr = np.clip(future_pred_logret, -0.5, 0.5)

    test_anchor = split.test_close
    test_actual_next = test_anchor * np.exp(split.Y_test[:, 0])
    test_pred_next = test_anchor * np.exp(test_lr[:, 0])

    # Empirical residual standard deviation per horizon step
    residuals = split.Y_test - test_lr
    emp_std = np.std(residuals, axis=0, ddof=1) if len(residuals) > 2 else np.zeros(split.horizon)
    daily_vol = float(np.std(split.Y_train[:, 0])) if len(split.Y_train) > 2 else 0.015
    floor_std = np.maximum(daily_vol, 0.008) * np.sqrt(np.arange(1, split.horizon + 1))
    sigma_h = np.maximum(emp_std, floor_std * 0.65)

    future_prices = split.last_close * np.exp(future_lr)
    ci_80_low = split.last_close * np.exp(future_lr - 1.2816 * sigma_h)
    ci_80_high = split.last_close * np.exp(future_lr + 1.2816 * sigma_h)
    ci_95_low = split.last_close * np.exp(future_lr - 1.9600 * sigma_h)
    ci_95_high = split.last_close * np.exp(future_lr + 1.9600 * sigma_h)

    future_dates = pd.bdate_range(start=split.last_date + pd.Timedelta(days=1), periods=split.horizon)

    return ForecastBundle(
        model_name=model_name,
        test_dates=split.test_dates,
        test_anchor_prices=test_anchor,
        test_actual_next_prices=test_actual_next,
        test_pred_next_prices=test_pred_next,
        future_dates=future_dates,
        future_prices=future_prices,
        ci_80_low=ci_80_low,
        ci_80_high=ci_80_high,
        ci_95_low=ci_95_low,
        ci_95_high=ci_95_high,
        feature_importance=feature_importance,
        training_loss_history=loss_history,
        notes=notes,
    )


def _run_legacy_keras_model(
    df: pd.DataFrame,
    horizon: int,
    train_ratio: float,
    model_path: Path = LEGACY_KERAS_MODEL,
) -> ForecastBundle:
    """Run the original pretrained Keras LSTM safely via Torch backend without test-set scaler leakage."""
    if not model_path.exists():
        raise FileNotFoundError(f"Legacy Keras model not found at {model_path}")

    os.environ.setdefault("KERAS_BACKEND", "torch")
    os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "keras_home"))
    import keras  # Local import after backend env configuration

    model = keras.models.load_model(str(model_path), compile=False)

    close_vals = df["Close"].to_numpy(dtype=np.float64).reshape(-1, 1)
    dates = df.index
    split_idx = int(len(close_vals) * train_ratio)
    if split_idx < 105 or (len(close_vals) - split_idx) < 10:
        raise ValueError("Legacy 100-day Keras model requires at least 150+ rows for train/test evaluation.")

    # Fit scaler strictly on training split (fixes original data-leakage bug)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(close_vals[:split_idx])
    scaled_all = scaler.transform(close_vals).ravel()

    # Build 100-day windows for test predictions: anchor t predicts t+1
    x_test, anchor_prices, actual_next, test_dates_list = [], [], [], []
    for t in range(split_idx - 1, len(scaled_all) - 1):
        if t < 99:
            continue
        x_test.append(scaled_all[t - 99 : t + 1])
        anchor_prices.append(float(close_vals[t, 0]))
        actual_next.append(float(close_vals[t + 1, 0]))
        test_dates_list.append(dates[t])

    x_arr = np.asarray(x_test, dtype=np.float32)[..., np.newaxis]
    pred_scaled = model.predict(x_arr, verbose=0)
    pred_next = scaler.inverse_transform(pred_scaled).ravel()
    anchor_arr = np.asarray(anchor_prices, dtype=np.float64)
    actual_arr = np.asarray(actual_next, dtype=np.float64)

    # Recursive multi-step forecast from latest 100 days
    window = list(scaled_all[-100:])
    future_scaled = []
    for _ in range(horizon):
        x_in = np.asarray(window[-100:], dtype=np.float32).reshape(1, 100, 1)
        val = float(model.predict(x_in, verbose=0)[0][0])
        future_scaled.append(val)
        window.append(val)

    future_prices = scaler.inverse_transform(np.asarray(future_scaled).reshape(-1, 1)).ravel()
    last_close = float(close_vals[-1, 0])
    last_date = pd.Timestamp(dates[-1])

    # Residual log-return sigma for confidence intervals
    log_err = np.log(np.maximum(actual_arr, 1e-6) / np.maximum(pred_next, 1e-6))
    base_sigma = max(float(np.std(log_err, ddof=1)) if len(log_err) > 2 else 0.02, 0.01)
    sigma_h = base_sigma * np.sqrt(np.arange(1, horizon + 1))

    ci_80_low = future_prices * np.exp(-1.2816 * sigma_h)
    ci_80_high = future_prices * np.exp(1.2816 * sigma_h)
    ci_95_low = future_prices * np.exp(-1.9600 * sigma_h)
    ci_95_high = future_prices * np.exp(1.9600 * sigma_h)
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

    return ForecastBundle(
        model_name="Legacy Pretrained Keras LSTM",
        test_dates=pd.DatetimeIndex(test_dates_list),
        test_anchor_prices=anchor_arr,
        test_actual_next_prices=actual_arr,
        test_pred_next_prices=pred_next,
        future_dates=future_dates,
        future_prices=future_prices,
        ci_80_low=ci_80_low,
        ci_80_high=ci_80_high,
        ci_95_low=ci_95_low,
        ci_95_high=ci_95_high,
        notes=(
            f"Pretrained GOOG univariate Close model ({last_close:.2f} latest close) evaluated with "
            "leakage-free train-only MinMaxScaler."
        ),
    )


def run_forecast_pipeline(
    model_choice: str,
    df: pd.DataFrame,
    split: SupervisedSplit,
    train_ratio: float = 0.8,
) -> ForecastBundle:
    """Execute the selected forecasting model and return standardized predictions."""
    if model_choice == "LightGBM Multi-Horizon":
        test_lr, future_lr, imp_df = _train_lightgbm(split)
        return _build_logret_forecast_bundle(
            model_name=model_choice,
            split=split,
            test_pred_logret=test_lr,
            future_pred_logret=future_lr,
            feature_importance=imp_df,
            notes="Direct multi-horizon LightGBM trained on 21 stationary technical & volume features.",
        )

    if model_choice == "PyTorch Sequence LSTM":
        test_lr, future_lr, loss_hist = _train_pytorch_lstm(split)
        return _build_logret_forecast_bundle(
            model_name=model_choice,
            split=split,
            test_pred_logret=test_lr,
            future_pred_logret=future_lr,
            loss_history=loss_hist,
            notes=f"2-layer PyTorch LSTM (lookback={split.lookback}d) with Huber loss & early stopping.",
        )

    if model_choice == "Hybrid Ensemble (LSTM + LightGBM)":
        lgb_test_lr, lgb_future_lr, imp_df = _train_lightgbm(split)
        lstm_test_lr, lstm_future_lr, loss_hist = _train_pytorch_lstm(split)

        # Zero-leakage calibrated blend (never peeks at Y_test to tune weights)
        w_lgb, w_lstm = 0.55, 0.45

        blend_test_lr = w_lgb * lgb_test_lr + w_lstm * lstm_test_lr
        blend_future_lr = w_lgb * lgb_future_lr + w_lstm * lstm_future_lr
        return _build_logret_forecast_bundle(
            model_name=model_choice,
            split=split,
            test_pred_logret=blend_test_lr,
            future_pred_logret=blend_future_lr,
            feature_importance=imp_df,
            loss_history=loss_hist,
            notes=f"Calibrated blend ({w_lgb:.0%} LightGBM + {w_lstm:.0%} PyTorch LSTM) on stationary features.",
        )

    if model_choice == "Legacy Pretrained Keras LSTM":
        return _run_legacy_keras_model(df=df, horizon=split.horizon, train_ratio=train_ratio)

    raise ValueError(f"Unsupported model choice: {model_choice}")
