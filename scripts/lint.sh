#!/bin/bash
set -e

echo "🔍 Running code quality checks..."

echo "Running flake8..."
uv run flake8 backend/ --max-line-length=88 --extend-ignore=E203,W503

echo "Running mypy..."
uv run mypy backend/

echo "✅ All linting checks passed!"