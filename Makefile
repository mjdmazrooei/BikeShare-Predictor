SHELL := /bin/bash
PY := python

.PHONY: help data features train evaluate api test clean

help:
	@echo "Targets:"
	@echo "  make data       - Download UCI bikeshare data into data/raw/"
	@echo "  make features   - Build leakage-safe features into data/processed/"
	@echo "  make train      - Train models into models/"
	@echo "  make evaluate   - Evaluate + drift report into reports/"
	@echo "  make api        - Run FastAPI server"
	@echo "  make test       - Run unit tests"
	@echo "  make clean      - Remove artifacts (data/processed, models, reports)"

data:
	$(PY) scripts/download_data.py

features:
	$(PY) scripts/make_features.py

train:
	$(PY) scripts/train.py

evaluate:
	$(PY) scripts/evaluate.py
	$(PY) scripts/monitor.py

api:
	uvicorn api.app:app --reload --host 127.0.0.1 --port 8000

test:
	pytest -q

clean:
	rm -rf data/processed/* models/* reports/*
	@echo "Cleaned."
