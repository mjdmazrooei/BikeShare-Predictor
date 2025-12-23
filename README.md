# Bike-share Demand Forecasting (End-to-End, Production-Ready)

This repo is a **complete, from-scratch** data science project: data ingestion → EDA → feature engineering → time-series CV modeling → prediction intervals → evaluation → drift monitoring → API deployment.

**Use case:** forecast hourly bike demand for operations planning (rebalancing, staffing, maintenance).

## Highlights
- **Proper time-series validation** (walk-forward splits) and leakage-safe feature generation
- Strong baselines (seasonal naïve) + ML models (GBDT) + **quantile models** for prediction intervals
- Reproducible pipeline: `make data`, `make features`, `make train`, `make evaluate`
- **Monitoring**: drift + residual health report (PSI, KS test, error diagnostics) saved to `reports/`
- **FastAPI** service to serve forecasts locally or in Docker
- Basic CI with unit tests

---

## Quickstart

### 1) Create environment
```bash
python -m venv .venv
source .venv/bin/activate  # (Windows) .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Download data (UCI Bike Sharing Dataset)
```bash
make data
```

### 3) Build features
```bash
make features
```

### 4) Train models
```bash
make train
```

### 5) Evaluate + produce reports
```bash
make evaluate
```

### 6) Run API
```bash
make api
# open http://127.0.0.1:8000/docs
```

---

## Project Structure
```
.
├── api/                     # FastAPI app for inference
├── data/
│   ├── raw/                 # downloaded data
│   └── processed/           # feature table
├── models/                  # trained models + metadata
├── reports/                 # evaluation + drift reports
├── src/bikeshare/
│   ├── config.py
│   ├── data.py              # download + load
│   ├── features.py          # leakage-safe feature engineering
│   ├── modeling.py          # train + inference helpers
│   ├── metrics.py
│   └── monitoring.py        # drift + residual monitoring
├── scripts/                 # CLI entrypoints
├── tests/                   # minimal unit tests
└── Makefile
```

---

## Modeling Approach (summary)
- **Target**: `cnt` (hourly total rentals)
- **Features**
  - calendar: hour, day-of-week, month, is_weekend, US holiday
  - lags: `cnt_lag_1`, `cnt_lag_24`, `cnt_lag_168` (1h, 24h, 7d)
  - rolling stats: 24h and 7d rolling mean/std (shifted to avoid leakage)
  - weather: temp, hum, windspeed, weathersit, season, workingday
- **Validation**: walk-forward `TimeSeriesSplit`
- **Models**
  - mean model: `HistGradientBoostingRegressor`
  - interval models: quantile `GradientBoostingRegressor(loss="quantile")` at q=0.1, 0.9

---

## Reproducibility Notes
- All paths are centralized in `src/bikeshare/config.py`
- Feature engineering is deterministic and leakage-safe by shifting before rolling.
- Training writes:
  - `models/model_mean.pkl`
  - `models/model_q10.pkl`, `models/model_q90.pkl`
  - `models/feature_schema.json` and `models/train_metadata.json`

---

## License
MIT
