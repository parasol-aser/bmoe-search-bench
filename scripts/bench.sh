#!/usr/bin/env bash
# Run and score SWE-Explore for one model tag against its proxy. usage: bench.sh <tag> <proxy_port> [swe]
# LIMIT=N runs only the first N items; EXTRA_BODY=JSON adds fields to every SWE-Explore request; SET=subset20.json (default) names the item list. Runs resume.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ] || [ "${3-swe}" != swe ]; then
  echo "usage: bench.sh <tag> <proxy_port> [swe]" >&2
  exit 2
fi
tag=$1
port=$2
SET=${SET:-subset20.json}
# Use a distinct tag when changing search strategy so resume keeps runs separate.
search_flags=()
if [ "${FOCUSED_SEARCH:-0}" = 1 ]; then
  search_flags+=(--focused-search --tool-output-chars "${TOOL_OUTPUT_CHARS:-3000}")
fi
cd "$ROOT/swe-explore"
.venv/bin/python run_explore.py --base-url "http://127.0.0.1:$port/v1" --model "$tag" \
  --instances "$SET" --out "runs/$tag" --max-turns "${MAX_TURNS:-15}" --max-tokens-per-turn 1024 --ctx-budget-tokens 28000 \
  ${search_flags[@]+"${search_flags[@]}"} --resume ${LIMIT:+--limit "$LIMIT"} ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"}
.venv/bin/python score_explore.py --predictions "runs/$tag/predictions.jsonl" --instances "$SET"
