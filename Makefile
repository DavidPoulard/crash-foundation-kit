.PHONY: setup lint typecheck test check demo studio clean docker-build

setup:
	uv sync --extra dev

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

typecheck:
	uv run mypy src

test:
	uv run pytest -v --cov=cfk --cov-report=term-missing

check: lint typecheck test

demo:
	uv run cfk demo --output-dir outputs/demo

studio:
	@echo "Opening CFK Crash Surrogate 3D Studio at http://localhost:8080 ..."
	python3 -m http.server 8080 -d docs/demo

docker-build:
	docker build -t cfk-opencourant:latest .

clean:
	rm -rf outputs/ runs/ .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
