# Contributing

1. Fork and clone the repository.
2. Create a Python 3.10+ virtual environment.
3. Run `python -m pip install -e ".[dev]"`.
4. Add tests for every behavior change.
5. Run `pytest`, `ruff check src tests`, `ruff format --check src tests`,
   `mypy src`, and `python -m build`.
6. Open a focused pull request with the motivation and compatibility impact.

Provider changes must use official API documentation and mock transports in unit
tests. Never add real API keys or make live provider calls in default tests.
