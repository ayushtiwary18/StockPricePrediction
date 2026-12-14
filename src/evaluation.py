"""Out-of-sample regression metrics, naive baseline comparison, and strategy backtesting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True)
class RegressionMetrics:
    """Forecast accuracy metrics benchmarked against a naive persistence baseline."""

    rmse: float
    mae: float
    mape: float
    r2: float
    directional_accuracy: float
    naive_rmse: float
    naive_mae: float
    skill_vs_naive_pct: float


@dataclass
class BacktestSummary:
    """Causal out-of-sample trading simulation results."""

    total_return_pct: float
    buy_hold_return_pct: float
    excess_return_pct: float
    annualized_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    num_trades: int
    equity_df: pd.DataFrame


def compute_regression_metrics(
    actual_next_prices: np.ndarray,
    pred_next_prices: np.ndarray,
    anchor_prices: np.ndarray,
) -> RegressionMetrics:
    """Evaluate 1-step-ahead price forecasts against actual prices and a random-walk baseline."""
    actual = np.asarray(actual_next_prices, dtype=np.float64).ravel()
    pred = np.asarray(pred_next_prices, dtype=np.float64).ravel()
    anchor = np.asarray(anchor_prices, dtype=np.float64).ravel()

    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    safe_actual = np.where(np.abs(actual) < 1e-9, 1e-9, actual)
    mape = float(np.mean(np.abs((actual - pred) / safe_actual)) * 100.0)
    r2 = float(r2_score(actual, pred)) if len(actual) > 1 else 0.0

    # Directional accuracy on next-day return direction
    actual_dir = np.sign(actual - anchor)
    pred_dir = np.sign(pred - anchor)
    valid_moves = actual_dir != 0
    if np.any(valid_moves):
        directional_accuracy = float(np.mean(actual_dir[valid_moves] == pred_dir[valid_moves]) * 100.0)
    else:
        directional_accuracy = 50.0

    # Naive persistence baseline: tomorrow's price == today's price
    naive_rmse = float(np.sqrt(mean_squared_error(actual, anchor)))
    naive_mae = float(mean_absolute_error(actual, anchor))
    skill_pct = float((1.0 - (rmse / naive_rmse)) * 100.0) if naive_rmse > 1e-12 else 0.0

    return RegressionMetrics(
        rmse=rmse,
        mae=mae,
        mape=mape,
        r2=r2,
        directional_accuracy=directional_accuracy,
        naive_rmse=naive_rmse,
        naive_mae=naive_mae,
        skill_vs_naive_pct=skill_pct,
    )


def _max_drawdown_pct(equity_curve: pd.Series) -> float:
    """Compute maximum peak-to-trough percentage drawdown."""
    rolling_peak = equity_curve.cummax()
    drawdown = (equity_curve / rolling_peak - 1.0) * 100.0
    return float(drawdown.min())


def run_trading_backtest(
    dates: pd.DatetimeIndex,
    anchor_prices: np.ndarray,
    actual_next_prices: np.ndarray,
    pred_next_prices: np.ndarray,
    transaction_cost_bps: float = 10.0,
    min_expected_return_pct: float = 0.0,
) -> BacktestSummary:
    """Simulate a causal Long/Cash strategy driven by 1-step predicted returns."""
    anchor = np.asarray(anchor_prices, dtype=np.float64).ravel()
    actual_next = np.asarray(actual_next_prices, dtype=np.float64).ravel()
    pred_next = np.asarray(pred_next_prices, dtype=np.float64).ravel()

    realized_ret = (actual_next / anchor) - 1.0
    expected_ret = (pred_next / anchor) - 1.0
    threshold = min_expected_return_pct / 100.0

    # Position decided at close of day t, held through day t+1
    position = (expected_ret > threshold).astype(np.float64)
    prev_position = np.concatenate([[0.0], position[:-1]])
    turnover = np.abs(position - prev_position)
    cost_rate = transaction_cost_bps / 10000.0

    strategy_ret = position * realized_ret - turnover * cost_rate
    strategy_equity = 100.0 * np.cumprod(1.0 + strategy_ret)
    buy_hold_equity = 100.0 * np.cumprod(1.0 + realized_ret)

    equity_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Strategy_Equity": strategy_equity,
            "BuyHold_Equity": buy_hold_equity,
            "Position": position.astype(int),
            "Strategy_Return_Pct": strategy_ret * 100.0,
            "BuyHold_Return_Pct": realized_ret * 100.0,
        }
    )
    rolling_peak = equity_df["Strategy_Equity"].cummax()
    equity_df["Drawdown_Pct"] = (equity_df["Strategy_Equity"] / rolling_peak - 1.0) * 100.0

    n_days = max(len(strategy_ret), 1)
    total_return_pct = float(strategy_equity[-1] - 100.0)
    buy_hold_return_pct = float(buy_hold_equity[-1] - 100.0)
    excess_return_pct = total_return_pct - buy_hold_return_pct

    years = n_days / 252.0
    final_mult = max(strategy_equity[-1] / 100.0, 1e-6)
    annualized_return_pct = float((final_mult ** (1.0 / max(years, 1e-3)) - 1.0) * 100.0)

    ret_std = float(np.std(strategy_ret, ddof=1)) if n_days > 1 else 0.0
    sharpe_ratio = float((np.mean(strategy_ret) / ret_std) * np.sqrt(252.0)) if ret_std > 1e-12 else 0.0
    max_dd = _max_drawdown_pct(equity_df["Strategy_Equity"])

    active_days = strategy_ret[position > 0]
    win_rate_pct = float(np.mean(active_days > 0) * 100.0) if len(active_days) > 0 else 0.0
    num_trades = int(np.sum(turnover > 0))

    return BacktestSummary(
        total_return_pct=total_return_pct,
        buy_hold_return_pct=buy_hold_return_pct,
        excess_return_pct=excess_return_pct,
        annualized_return_pct=annualized_return_pct,
        sharpe_ratio=sharpe_ratio,
        max_drawdown_pct=max_dd,
        win_rate_pct=win_rate_pct,
        num_trades=num_trades,
        equity_df=equity_df,
    )
