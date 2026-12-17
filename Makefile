.PHONY: help setup data train evaluate backtest docs api-docs eda report test lint format run api app mlflow docker clean

help:  ## Show available commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

setup:  ## Install dependencies and git hooks
	uv sync
	uv run pre-commit install

data:  ## Download raw deals (cached) and build the clean table
	uv run python -m housing_price.ingest
	uv run python -m housing_price.clean

train:  ## Tune, calibrate, run the frozen evaluation, refit; save model and figures
	uv run python -m housing_price.train
	uv run python -m housing_price.eval_report
	uv run python -m housing_price.report
	uv run python -m housing_price.docs_metrics

evaluate:  ## Rebuild the evaluation details (deciles, worst misses) from the frozen run
	uv run python -m housing_price.eval_report

backtest:  ## Rolling-origin backtest over the last 5 six-month windows
	uv run python -m housing_price.backtest

docs:  ## Write the metrics in README.md and MODEL_CARD.md from models/evaluation
	uv run python -m housing_price.docs_metrics

api-docs:  ## Regenerate the published API reference (docs/api)
	uv run python scripts/export_openapi.py

eda:  ## Build and execute the EDA notebook
	uv run python notebooks/build_eda.py
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

report:  ## Regenerate README figures from the saved model
	uv run python -m housing_price.report

test:  ## Run the test suite
	uv run pytest

lint:  ## Check code style
	uv run ruff check src tests app scripts
	uv run ruff format --check src tests app scripts

format:  ## Auto-fix code style
	uv run ruff check --fix src tests app scripts
	uv run ruff format src tests app scripts

run:  ## Start the API (port 8000) and the Streamlit UI (port 8501)
	uv run uvicorn housing_price.api:app --port 8000 & \
	uv run streamlit run app/streamlit_app.py --server.port 8501; \
	kill %1

api:  ## Start only the API
	uv run uvicorn housing_price.api:app --reload --port 8000

app:  ## Start only the Streamlit UI
	uv run streamlit run app/streamlit_app.py

mlflow:  ## Open the MLflow experiment browser on port 5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker:  ## Build and start API + UI with docker compose
	docker compose up --build

clean:  ## Remove generated data, models and caches (keeps raw downloads)
	rm -rf data/processed/*.parquet models/*.joblib models/*.parquet mlflow.db .pytest_cache
