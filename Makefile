.PHONY: setup run run-fast serve test test-all lint typecheck check dashboard dashboard-dev

setup:            ## Install Python and dashboard dependencies
	uv sync
	cd dashboard && npm ci

run:              ## Full autopilot run (Claude if credentials exist, else offline)
	uv run growthpilot run

run-fast:         ## Quick smoke run (fewer bootstrap draws and bandit replays)
	uv run growthpilot run --fast --llm offline

serve:            ## Decision API on http://127.0.0.1:8000/docs
	uv run growthpilot serve

test:             ## Unit tests
	uv run pytest -m "not slow"

test-all:         ## Unit + end-to-end tests (needs the dataset; downloads it if missing)
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy src

check: lint typecheck test

dashboard:        ## Build the static dashboard (reads dashboard/public/data)
	cd dashboard && npm run build

dashboard-dev:
	cd dashboard && npm run dev
