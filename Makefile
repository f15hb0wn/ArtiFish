.PHONY: setup lint format test integration build

setup:        ## Core plus developer tools
	uv sync --group dev

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

test:         ## Fast, offline, no GPU libraries needed
	uv run pytest tests/unit

integration:  ## Needs the optional extras; Docker for the Cassandra tests
	uv run --extra all --extra ocr pytest tests/integration

build:
	uv build
