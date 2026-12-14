# Stock Price Predictor (QuantPulse AI)

An easy-to-use, everyday Stock Price Forecast web app powered by a leakage-free **PyTorch LSTM + LightGBM** ensemble behind the scenes.

## Features for Everyday Users
- **Simple Stock Picker:** Choose popular companies by name (`Apple`, `Google`, `NVIDIA`, `Reliance`, `TCS`, `Bitcoin`, etc.) or type any symbol.
- **Plain-English Forecast & Confidence:** Clear `Likely to Rise` / `Likely Steady` / `Likely to Dip` outlook with expected price and likely range over the next 7, 14, or 30 market days.
- **Clean Price & Forecast Chart:** Interactive price history connected smoothly to the predicted path and expected price range.
- **Quick What-If Calculator:** Enter any amount to estimate its projected value and range.
- **Compare Popular Stocks:** Side-by-side comparison table across top companies.

## Project Structure
```text
├── app.py                     # Consumer-friendly Streamlit web app
├── requirements.txt           # Project dependencies
├── .streamlit/config.toml     # Dark theme configuration
├── src/
│   ├── config.py              # Popular stock labels, currencies, defaults
│   ├── data_loader.py         # yfinance OHLCV loader with fallbacks & metadata
│   ├── features.py            # 21 stationary features & leakage-free split builder
│   ├── models.py              # Hybrid Ensemble (PyTorch LSTM + LightGBM)
│   ├── evaluation.py          # Out-of-sample metrics & backtest engine
│   ├── signals.py             # Plain-English outlook & rationale generator
│   └── charts.py              # Clean Plotly visualizations
└── tests/
    └── test_pipeline.py       # Offline unit & end-to-end pipeline tests
```

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Tests
```bash
python -B -m unittest discover -s tests -v
```

> **Disclaimer:** For learning and informational use only—stock markets are unpredictable and this tool does not provide financial advice.
