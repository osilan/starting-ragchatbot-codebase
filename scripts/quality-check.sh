#!/bin/bash
set -e

echo "🚀 Running full code quality pipeline..."

# Format code
echo "Step 1: Code formatting"
./scripts/format.sh

# Run linting
echo "Step 2: Linting"
./scripts/lint.sh

# Run tests
echo "Step 3: Testing"
cd backend && uv run pytest

echo "🎉 All quality checks passed! Your code is ready."