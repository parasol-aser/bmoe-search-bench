#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (UD-Q4_K_M) on the GPU expert cache under a memory budget (needs patches/; Apple silicon, Metal).
# usage: serve_qwen4.sh [16g|6g] [port] [tag]        defaults: 16g, port 8788, tag qwen4-<budget>
#   16g  engine footprint peaks at about 14 GB: 10000 MiB expert cache, prompt batch 4096, cache-aware routing
#   6g   engine footprint peaks at about 6.0 GB (6119 MiB measured): 2900 MiB expert cache, prompt batch 2048,
#        prompts of up to 128 tokens on the host path, 128 MiB prefetch staging, no routing (see EXACT; with
#        routing the cache is 2850 MiB: routing's background reads add to the peak)
# The budget is the engine's physical footprint (Activity Monitor's "Memory"). The model file stays mapped and its
# pages are not counted: they are file cache the kernel can drop and read again from the SSD.
# Starts the engine on <port> and an OpenAI-compatible proxy on <port>+1000 (POST /v1/chat/completions; it turns
# Qwen's tool-call text into standard tool_calls). Footprint samples: logs/mem-<tag>-<time>.txt. Stop: scripts/down.sh <tag>
# env: EXACT=1 no cache-aware routing, EXACT=0 routing (generation picks among the cached experts: about 2.5x the
#      decode speed, but with a 6 GB cache it damages free-form answers). Default: routing at 16g, none at 6g.
#      DRAFT=2 MTP draft tokens;
#      MODEL=qwen4 (or qwen4-q3 ...: the budgets were measured with qwen4); DC_MB, UBATCH, CTX override the budget's
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"
budget=${1:-16g}; port=${2:-8788}; tag=${3:-qwen4-$budget}
case $budget in
  16g) dc=10000; ub=4096; small=128; prefetch=1024; exact=0 ;;
  6g)  dc=2900;  ub=2048; small=0;   prefetch=128;  exact=1 ;;
  *) echo "unknown budget $budget (16g | 6g)"; exit 1 ;;
esac
flags=(--dense-weights mmap --device-cache-small-prefill "$small" --device-cache-wide-prefetch "$prefetch"
       --mtp --draft "${DRAFT:-2}")
if [ "${EXACT:-$exact}" != 1 ]; then
  flags+=(--device-cache-route 8)
  [ "$budget" = 6g ] && dc=2850
fi
DC_MB=${DC_MB:-$dc} UBATCH=${UBATCH:-$ub} NLAYER=40 EXTRA_OV=per_layer_token_embd \
  scripts/up_gpu.sh "${MODEL:-qwen4}" "$port" "$tag" "${flags[@]}"
