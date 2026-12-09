# Contributing to agenteval

Thanks for your interest in contributing!

## Setup

```bash
git clone https://github.com/silver-aperture-consulting/agenteval.git
cd agent-eval
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e ".[dev,llm]"
```

## Running tests

```bash
python -m pytest tests/ -v
```

With coverage:

```bash
python -m pytest --cov=agenteval --cov-report=term-missing
```

## Code style

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting:

```bash
ruff check src/ tests/
ruff format src/ tests/
```

Line length is 100 characters. Target Python version is 3.11+.

## Pull request process

1. Fork the repository and create a feature branch (`git checkout -b feat/my-feature`).
2. Write tests for any new functionality.
3. Ensure all tests pass and coverage does not decrease.
4. Run `ruff check` and `ruff format` before committing.
5. Write a clear commit message describing your change.
6. Open a pull request against `main` with a description of what changed and why.

## Adding a new metric

1. Create `src/agenteval/metrics/your_metric.py` subclassing `BaseMetric`.
2. Implement the `name` property and `evaluate()` async method.
3. Add the metric class to `src/agenteval/metrics/__init__.py`.
4. Add tests in `tests/test_metrics_your_metric.py`.

## Adding a new adapter

1. Create `src/agenteval/adapters/your_adapter.py` subclassing `BaseAdapter`.
2. Use a `try/except ImportError` at module top for the third-party dependency.
3. Register in `src/agenteval/adapters/__init__.py` via lazy `__getattr__`.
4. Add tests with mocked dependencies.
