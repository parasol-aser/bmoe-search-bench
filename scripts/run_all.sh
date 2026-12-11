#!/usr/bin/env bash
# Run models through SWE-Explore, one engine loaded at a time. Everything resumes: rerun the same command.
# usage: run_all.sh [model ...]          default: qwen36 inkling-gsq qwen38-q2
# env:   PROFILE=cap16|real16   expert-cache sizes (config.sh); CACHE_MB=N overrides for every model given
#        PLAN_AUTO=1            let the engine's planner size everything instead (bmoe-server --auto)
#        LIMIT=N first N items of the set (default 10); SET=subset20.json
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"; mkdir -p logs
[ $# -gt 0 ] || set -- qwen36 inkling-gsq qwen38-q2
if [ "${BENCHES:-swe}" != swe ]; then
  echo "BENCHES supports only swe" >&2
  exit 2
fi
export LIMIT=${LIMIT-10} SET=${SET:-subset20.json}
port=8781
for model in "$@"; do
  cache=${CACHE_MB:-$(cache_mb "$model")} || exit 1
  scripts/up.sh "$model" "$port" "$cache" "$THREADS" "$model" || { echo "could not start $model"; exit 1; }
  echo "$(date '+%F %T') start $model swe (first ${LIMIT:-all} of $SET, cache $cache MiB)" | tee -a logs/queue.log
  scripts/bench.sh "$model" $((port+1000)) "swe" > "logs/bench-$model-swe.log" 2>&1
  echo "$(date '+%F %T') done  $model swe" | tee -a logs/queue.log
  scripts/down.sh "$model"
  port=$((port+1))
done
python3 scripts/report.py "$@"
