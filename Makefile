.PHONY: setup data etl baselines baselines-test test lint fmt

setup:          ## create .venv with everything needed for weeks 1-2
	uv sync --extra dev --extra data --extra spark --extra train

data:           ## download H&M CSVs from Kaggle (needs ~/.kaggle/kaggle.json)
	uv run python -m recsys.data.download

etl:            ## CSV -> typed parquet with PySpark (needs Java 17)
	uv run python -m recsys.data.etl

baselines:      ## popularity / repurchase on the validation week
	uv run python -m recsys.pipelines.baselines --stage val

baselines-test:
	uv run python -m recsys.pipelines.baselines --stage test

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff check --fix . && uv run ruff format .
