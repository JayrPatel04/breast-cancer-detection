.PHONY: install data prepare features baselines train evaluate report export pipeline app api test lint screenshots docker

CONFIG ?= configs/default.yaml
DATA   ?= data

install:          ## install the package + dev tools
	pip install -r requirements-dev.txt && pip install -e .

data:             ## download BreakHis (Kaggle API; `bash scripts/download_breakhis.sh ufpr` for the official mirror)
	bash scripts/download_breakhis.sh

prepare features baselines train evaluate report export:
	bcd $@ --config $(CONFIG) --data-root $(DATA)

pipeline:         ## full run: prepare → features → baselines → train → evaluate → report → export
	bcd all --config $(CONFIG) --data-root $(DATA)

app:              ## Streamlit UI on http://localhost:8501
	streamlit run app/streamlit_app.py

api:              ## REST API on http://localhost:8000/docs
	uvicorn api.main:app --port 8000

screenshots:      ## README screenshots (app must be running)
	python scripts/capture_screenshots.py

test:
	pytest -v

lint:
	ruff check . && ruff format --check .

docker:
	docker compose up --build
