#!/bin/bash
# Run this script inside Google Cloud Shell to start the app.
# Usage: bash cloudshell_run.sh

set -e

cd "$(dirname "$0")/backend"

echo "==> Installing Python dependencies..."
pip install -r requirements.txt -q

echo "==> Starting server on port 8080..."
echo ""
echo "  Once running, click the Web Preview button (top-right in Cloud Shell)"
echo "  and select 'Preview on port 8080'"
echo ""

ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY}" uvicorn main:app --host 0.0.0.0 --port 8080
