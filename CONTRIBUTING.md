# Contributing

```bash
uv sync --extra dev
uv run ruff check .
uv run mypy src/veridoc
PYTHONPATH=src uv run pytest --cov=veridoc --cov-report=term-missing --cov-fail-under=80
```

Requires system `tesseract-ocr` (`brew install tesseract` on macOS, `apt-get install tesseract-ocr` on Debian/Ubuntu).
