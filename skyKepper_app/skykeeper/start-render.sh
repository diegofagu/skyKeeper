#!/usr/bin/env bash
set -euo pipefail
exec python -m streamlit run frontend/streamlit_app.py --server.address "${SKYKEEPER_BIND_ADDRESS:-0.0.0.0}" --server.port "${PORT:-10000}"
