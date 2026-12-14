# QuantPulse AI — Stock Forecasting & Strategy Studio

An end-to-end, leakage-free quantitative stock forecasting and strategy analytics application built with **PyTorch**, **LightGBM**, **Plotly**, and **Streamlit**.

## Key Upgrades Over the Academic Prototype
- **Zero Data Leakage:** `RobustScaler` is fitted strictly on chronological training splits with an explicit horizon embargo gap—never on test prices.
- **Stationary Multi-Horizon Modeling:** Predicts direct `5–30`-day cumulative log-returns rather than raw price levels, enabling generalization across tickers, currencies, and all-time highs.
- **Multi-Model Engine:** Choose between **Hybrid Ensemble (PyTorch LSTM + LightGBM)**, **LightGBM Multi-Horizon**, **PyTorch Sequence LSTM**, or the **Legacy Pretrained Keras LSTM** (running via Keras 3 Torch backend).
- **Calibrated Confidence Intervals:** Displays 80% and 95% forecast uncertainty bands derived from out-of-sample horizon residuals.
- **Honest Benchmarking & Backtesting:** Compares every model against a **Naive Random-Walk Baseline** (`RMSE`, `MAE`, `MAPE`, `Directional Accuracy`, `Skill %`) and simulates a causal Long/Cash strategy with transaction costs (`Sharpe Ratio`, `Max Drawdown`, `Win Rate`).
- **Interactive FinTech UI:** Candlestick + Bollinger + Volume + Forecast Fan charts, RSI/MACD/Volatility workbench, multi-stock watchlist screener, and one-click CSV exports.

## Project Structure
```text
├── app.py                     # Streamlit FinTech dashboard
├── train.py                   # Reproducible CLI training & benchmarking script
├── requirements.txt           # Project dependencies
├── .streamlit/config.toml     # Dark FinTech theme configuration
├── models/
│   └── legacy_lstm.keras      # Pretrained legacy Keras LSTM model
├── src/
│   ├── config.py              # Market presets, currency symbols, defaults
│   ├── data_loader.py         # yfinance OHLCV fetcher, MultiIndex normalization, metadata
│   ├── features.py            # 21 stationary technical indicators & supervised tensor builder
│   ├── models.py              # Hybrid Ensemble, LightGBM, PyTorch LSTM, Legacy Keras adapter
│   ├── evaluation.py          # Regression metrics, naive baseline, causal backtester
│   ├── signals.py             # Composite 0–100 conviction engine & plain-English rationale
│   └── charts.py              # Interactive Plotly chart builders
└── tests/
    └── test_pipeline.py       # Offline unit & end-to-end pipeline tests
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Dashboard
```bash
streamlit run app.py
```

### 3. Run the Reproducible Training & Benchmark CLI
```bash
python train.py --ticker AAPL --horizon 7
```
Artifacts and JSON evaluation reports are written to `artifacts/`.

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

> **Disclaimer:** This project is intended for educational and quantitative research purposes only and does not constitute financial or investment advice.
