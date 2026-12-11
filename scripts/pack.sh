#!/usr/bin/env bash
# Pack the harness (scripts, subset lists, READMEs; no models, data, checkouts, venvs or results) to move to another machine.
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT/.."
tar -czf bmoe-search-bench.tgz --exclude='models' --exclude='server-data' --exclude='logs' --exclude='*.log' \
  --exclude='.venv' --exclude='__pycache__' --exclude='runs' --exclude='repos' --exclude='data' --exclude='third_party' \
  --exclude='paper' --exclude='scripts/local.env' --exclude='BigMoeOnEdge' "$(basename "$ROOT")"
ls -la "$PWD/bmoe-search-bench.tgz"
