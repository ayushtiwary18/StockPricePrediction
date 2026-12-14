"""Reproducible CLI pipeline for training, benchmarking, and saving forecast artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import joblib

from src.config import ARTIFACTS_DIR, DEFAULT_FEATURE_CONFIG, MODEL_OPTIONS
from src.data_loader import load_market_data
from src.evaluation import compute_regression_metrics, run_trading_backtest
from src.features import build_supervised_dataset, compute_technical_indicators
from src.models import run_forecast_pipeline


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for reproducible model training."""
    parser = argparse.ArgumentParser(description="Train and benchmark the Stock Forecasting pipeline.")
    parser.add_argument("--ticker", type=str, default="GOOG", help="Stock ticker symbol (e.g. GOOG, AAPL, INFY.NS).")
    parser.add_argument(
        "--start",
        type=str,
        default=(date.today() - timedelta(days=365 * 5)).isoformat(),
        help="Historical start date (YYYY-MM-DD).",
    )
    parser.add_argument("--end", type=str, default=date.today().isoformat(), help="End date (YYYY-MM-DD).")
    parser.add_argument("--horizon", type=int, default=7, help="Forecast horizon in trading days.")
    parser.add_argument("--train-ratio", type=float, default=0.80, help="Chronological train split ratio (0.50-0.90).")
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_OPTIONS[0],
        choices=MODEL_OPTIONS,
        help="Forecasting architecture to train.",
    )
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR, help="Directory to store artifacts.")
    return parser.parse_args()


def main() -> None:
    """Run data loading, feature engineering, training, evaluation, and artifact export."""
    args = parse_args()
    print(f"[1/4] Fetching market data for {args.ticker} ({args.start} -> {args.end})...")
    df = load_market_data(args.ticker, args.start, args.end)

    print(f"[2/4] Computing stationary indicators ({len(df)} trading days)...")
    feat_df = compute_technical_indicators(df, DEFAULT_FEATURE_CONFIG)
    split = build_supervised_dataset(
        feat_df,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        lookback=DEFAULT_FEATURE_CONFIG.lookback_window,
    )

    print(f"[3/4] Running '{args.model}' (train={len(split.X_train_tab)}, test={len(split.X_test_tab)})...")
    bundle = run_forecast_pipeline(args.model, df=df, split=split, train_ratio=args.train_ratio)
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
    )

    print("[4/4] Saving evaluation report and forecast bundle...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    safe_ticker = args.ticker.replace("^", "").replace("/", "_")
    bundle_path = args.output_dir / f"{safe_ticker}_forecast_bundle.joblib"
    report_path = args.output_dir / f"{safe_ticker}_metrics.json"

    joblib.dump({"bundle": bundle, "scaler": split.scaler}, bundle_path)
    report = {
        "ticker": args.ticker.upper(),
        "model": args.model,
        "horizon_days": args.horizon,
        "train_samples": int(len(split.X_train_tab)),
        "test_samples": int(len(split.X_test_tab)),
        "metrics": {
            "rmse": round(metrics.rmse, 4),
            "mae": round(metrics.mae, 4),
            "mape_pct": round(metrics.mape, 3),
            "r2": round(metrics.r2, 4),
            "directional_accuracy_pct": round(metrics.directional_accuracy, 2),
            "naive_rmse": round(metrics.naive_rmse, 4),
            "skill_vs_naive_pct": round(metrics.skill_vs_naive_pct, 2),
        },
        "backtest": {
            "strategy_return_pct": round(backtest.total_return_pct, 2),
            "buy_hold_return_pct": round(backtest.buy_hold_return_pct, 2),
            "sharpe_ratio": round(backtest.sharpe_ratio, 3),
            "max_drawdown_pct": round(backtest.max_drawdown_pct, 2),
            "win_rate_pct": round(backtest.win_rate_pct, 2),
            "num_trades": backtest.num_trades,
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Benchmark Summary ===")
    print(json.dumps(report, indent=2))
    print(f"Saved artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
