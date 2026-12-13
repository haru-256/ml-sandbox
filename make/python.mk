HAS_CUDA := $(shell command -v nvcc 2> /dev/null && echo 1 || echo 0)

.PHONY: lint typecheck fmt test clean-cache lock

lint: ## Run Ruff and ty
	uv run --group lint ruff check .
	$(MAKE) typecheck

typecheck: ## Check types with ty
	uv run --group lint ty check .

fmt: ## Run formatter
	uv run --group lint ruff check --fix .
	uv run --group lint ruff format .

test: ## Run tests
	uv run pytest . -v

clean-cache: ## Remove cache files
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +

lock: ## Lock dependencies
	uv lock
