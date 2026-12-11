#!/usr/bin/env bash
# Start bmoe-server for one model under the memory budget.
# usage: serve.sh <model> <port> <cache_mb> <threads> [extra engine flags...]
# PLAN_AUTO=1 lets the engine's own planner (--auto) size everything from the machine instead of the fixed flags.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
name=$1; port=$2; cache=$3; threads=$4; shift 4
M=$(model_path "$name")
[ -f "$M" ] || { echo "model file missing: $M" >&2; exit 1; }
common=(--chat-only --port "$port" --data-dir "$ROOT/server-data/$name-$port" --models-dir "$MODELS" -m "$M" --ctx-size 32768)
if [ "${PLAN_AUTO:-0}" = 1 ]; then
  exec "$BMOE_BIN/bmoe-server" --auto "${common[@]}" "$@"
fi
# --no-auto: no planning, exactly these flags. Streaming with a fixed cache is what bounds the footprint:
#   --moe-stream/--cache-mb   experts read from storage, the most-used kept in a cache of this size
#   --row-stream              the token-embedding table served from storage (28 GB of Qwen3.8 otherwise)
#   --dense-weights anon + --release-mmap   the always-needed weights in our own memory, the file unmapped
#   --ubatch 1024             bounds the compute buffers a long prompt needs
exec "$BMOE_BIN/bmoe-server" --no-auto "${common[@]}" --moe-stream --overlap --cache-mb "$cache" --row-stream \
  --dense-weights anon --release-mmap --ubatch 1024 --threads "$threads" --threads-batch "$THREADS_BATCH" "$@"
