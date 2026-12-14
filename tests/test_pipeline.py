"""Offline unit and end-to-end tests for features, models, evaluation, signals, and charts."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.charts import (
    build_backtest_chart,
    build_feature_importance_chart,
    build_price_forecast_chart,
    build_recent_accuracy_chart,
    build_simple_forecast_chart,
    build_technical_chart,
    build_validation_chart,
)
from src.data_loader import _flatten_ohlcv_columns, get_currency_symbol
from src.evaluation import compute_regression_metrics, run_trading_backtest
from src.features import MODEL_FEATURE_COLUMNS, build_supervised_dataset, compute_technical_indicators
from src.models import run_forecast_pipeline
from src.signals import generate_consumer_summary, generate_signal_report


def _make_synthetic_ohlcv(n_days: int = 360, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic geometric Brownian motion OHLCV dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    log_rets = rng.normal(loc=0.0004, scale=0.015, size=n_days)
    close = 150.0 * np.exp(np.cumsum(log_rets))
    open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n_days))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n_days)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n_days)))
    volume = rng.integers(500_000, 5_000_000, size=n_days).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


class TestDataAndFeatures(unittest.TestCase):
    """Verify data normalization and leakage-free feature engineering."""

    def test_currency_and_multiindex_flattening(self) -> None:
        self.assertEqual(get_currency_symbol("INR"), "₹")
        self.assertEqual(get_currency_symbol("USD"), "$")
        cols = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Open", "AAPL")])
        df = pd.DataFrame([[100.0, 99.0]], columns=cols)
        flat = _flatten_ohlcv_columns(df)
        self.assertEqual(list(flat.columns), ["Close", "Open"])

    def test_indicators_bounded_and_causal(self) -> None:
        df = _make_synthetic_ohlcv(260)
        feat_full = compute_technical_indicators(df)
        for col in MODEL_FEATURE_COLUMNS:
            self.assertIn(col, feat_full.columns)

        valid_rsi = feat_full["rsi_14"].dropna()
        self.assertTrue(((valid_rsi >= 0.0) & (valid_rsi <= 100.0)).all())

        # Causality check: altering the last 10 days must not change day 150 features
        df_perturbed = df.copy()
        df_perturbed.iloc[-10:, df_perturbed.columns.get_loc("Close")] *= 1.8
        feat_perturbed = compute_technical_indicators(df_perturbed)
        pd.testing.assert_series_equal(
            feat_full.loc[df.index[150], MODEL_FEATURE_COLUMNS],
            feat_perturbed.loc[df.index[150], MODEL_FEATURE_COLUMNS],
        )

    def test_supervised_split_embargo_and_shapes(self) -> None:
        df = _make_synthetic_ohlcv(300)
        feat_df = compute_technical_indicators(df)
        horizon = 7
        lookback = 30
        split = build_supervised_dataset(feat_df, horizon=horizon, train_ratio=0.8, lookback=lookback)

        self.assertEqual(split.X_train_tab.shape[1], len(MODEL_FEATURE_COLUMNS))
        self.assertEqual(split.X_train_seq.shape[1:], (lookback, len(MODEL_FEATURE_COLUMNS)))
        self.assertEqual(split.Y_train.shape[1], horizon)
        self.assertEqual(split.Y_test.shape[1], horizon)
        # Ensure strict chronological embargo: last train date is strictly before first test date
        self.assertLess(split.train_dates[-1], split.test_dates[0])


class TestEvaluationAndSignals(unittest.TestCase):
    """Verify accuracy metrics, causal backtester, and signal scoring."""

    def test_metrics_and_naive_skill(self) -> None:
        anchor = np.array([100.0, 102.0, 101.0, 105.0])
        actual = np.array([102.0, 101.0, 105.0, 107.0])
        pred = np.array([101.8, 101.2, 104.5, 106.8])

        m = compute_regression_metrics(actual, pred, anchor)
        self.assertEqual(m.directional_accuracy, 100.0)
        self.assertGreater(m.skill_vs_naive_pct, 50.0)
        self.assertLess(m.rmse, m.naive_rmse)

    def test_backtest_transaction_costs(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=4)
        anchor = np.array([100.0, 110.0, 110.0, 100.0])
        actual = np.array([110.0, 110.0, 100.0, 105.0])
        # Predict up on days 0 and 3, flat/down on days 1 and 2
        pred = np.array([105.0, 109.0, 108.0, 103.0])

        bt_zero = run_trading_backtest(dates, anchor, actual, pred, transaction_cost_bps=0.0)
        bt_cost = run_trading_backtest(dates, anchor, actual, pred, transaction_cost_bps=25.0)
        self.assertGreater(bt_zero.total_return_pct, bt_cost.total_return_pct)
        self.assertGreaterEqual(bt_cost.num_trades, 2)


class TestEndToEndForecasting(unittest.TestCase):
    """Smoke tests for all forecasting engines and Plotly charts."""

    def setUp(self) -> None:
        self.df = _make_synthetic_ohlcv(340)
        self.feat_df = compute_technical_indicators(self.df)
        self.split = build_supervised_dataset(self.feat_df, horizon=7, train_ratio=0.8, lookback=30)

    def _assert_bundle_valid(self, bundle, horizon: int = 7) -> None:
        self.assertEqual(len(bundle.future_prices), horizon)
        self.assertEqual(len(bundle.future_dates), horizon)
        self.assertTrue(np.all(bundle.future_prices > 0))
        self.assertTrue(np.all(bundle.ci_95_low <= bundle.ci_80_low))
        self.assertTrue(np.all(bundle.ci_80_low <= bundle.future_prices))
        self.assertTrue(np.all(bundle.future_prices <= bundle.ci_80_high))
        self.assertTrue(np.all(bundle.ci_80_high <= bundle.ci_95_high))

    def test_hybrid_ensemble_and_charts(self) -> None:
        bundle = run_forecast_pipeline(
            "Hybrid Ensemble (LSTM + LightGBM)",
            df=self.df,
            split=self.split,
            train_ratio=0.8,
        )
        self._assert_bundle_valid(bundle)
        self.assertIsNotNone(bundle.feature_importance)

        metrics = compute_regression_metrics(
            bundle.test_actual_next_prices,
            bundle.test_pred_next_prices,
            bundle.test_anchor_prices,
        )
        backtest = run_trading_backtest(
            bundle.test_dates,
            bundle.test_anchor_prices,
            bundle.test_actual_next_prices,
            bundle.test_pred_next_prices,
        )
        signal = generate_signal_report(
            self.feat_df,
            bundle.future_prices,
            self.split.last_close,
            metrics.directional_accuracy,
        )
        self.assertGreaterEqual(signal.conviction_score, 5)
        self.assertLessEqual(signal.conviction_score, 95)
        self.assertGreater(len(signal.drivers), 0)

        # Verify all Plotly figure builders and consumer summary succeed
        summary = generate_consumer_summary(
            self.feat_df,
            bundle.future_prices,
            self.split.last_close,
            metrics.directional_accuracy,
        )
        self.assertIn(summary.outlook_label, {"Likely to Rise", "Likely Steady", "Likely to Dip"})
        self.assertGreater(len(summary.reasons), 0)
        self.assertIsNotNone(build_simple_forecast_chart(self.df, bundle, "$"))
        self.assertIsNotNone(
            build_simple_forecast_chart(self.df, bundle, "$", chart_style="Detailed Candles")
        )
        self.assertIsNotNone(build_recent_accuracy_chart(bundle, "$"))
        self.assertIsNotNone(build_price_forecast_chart(self.feat_df, bundle, "$"))
        self.assertIsNotNone(build_validation_chart(bundle, "$"))
        self.assertIsNotNone(build_technical_chart(self.feat_df))
        self.assertIsNotNone(build_backtest_chart(backtest))
        self.assertIsNotNone(build_feature_importance_chart(bundle.feature_importance))


if __name__ == "__main__":
    unittest.main()
