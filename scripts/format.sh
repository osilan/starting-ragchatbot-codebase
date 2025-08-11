#!/bin/bash
set -e

echo "🔧 Formatting Python code..."
echo "Running Black..."
uv run black .

echo "Running isort..."
uv run isort .

echo "✅ Code formatting complete!"