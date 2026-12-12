#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (UD-Q4_K_M) on the GPU expert cache under a memory budget (needs patches/; Apple silicon, Metal).
# usage: serve_qwen4.sh [16g|6g] [port] [tag]        defaults: 16g, port 8788, tag qwen4-<budget>
#   16g  engine footprint peaks at about 15 GB (14970 MiB measured): 10900 MiB expert cache, prompt batch 4096, cache-aware routing,
#        16-bit KV cache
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
#      NGRAM=1 n-gram drafts before the MTP head at 16g (faster turns, but on SWE-Explore they cut turns per item
#      and recall: F1 0.21 against 0.25);
#      SMALL_PREFILL overrides the new-token cutoff for cache-served prefill (16g 128, 6g 0).
#      WIDE_PREFETCH_MB overrides the total staging budget (16g 1024, 6g 128). Check peak memory if increased.
#      BUFFERED_READS=1 lets the OS cache file pages read on expert misses (experimental).
#      MODEL=qwen4 (or qwen4-q3 ...: the budgets were measured with qwen4); DC_MB, UBATCH, CTX override the budget's
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"
budget=${1:-16g}; port=${2:-8788}; tag=${3:-qwen4-$budget}
case $budget in
  16g) dc=10900; ub=4096; small=128; prefetch=1024; exact=0 ;;
  6g)  dc=2900;  ub=2048; small=0;   prefetch=128;  exact=1 ;;
  *) echo "unknown budget $budget (16g | 6g)"; exit 1 ;;
esac
flags=(--dense-weights mmap --device-cache-small-prefill "${SMALL_PREFILL:-$small}"
       --device-cache-wide-prefetch "${WIDE_PREFETCH_MB:-$prefetch}"
       --mtp --draft "${DRAFT:-2}")
# 16g: a 16-bit KV cache (flash attention runs faster on it, +300 MiB at 32k). NGRAM=1 drafts from a match in the
# text first (paths, code the model copies) and runs the MTP head only where nothing matches
# --batch 4096: the MTP head reserves its rows for one call (1 GiB at a 32k context, 128 MiB here), handed to the cache
[ "$budget" = 16g ] && flags+=(-ctk f16 -ctv f16 --batch 4096)
[ "$budget" = 16g ] && [ "${NGRAM:-0}" = 1 ] && flags+=(--draft-ngram-first --ngram-min-match 6 --draft-ngram-max 7)
if [ "${BUFFERED_READS:-0}" = 1 ]; then
  flags+=(--device-cache-buffered-reads)
fi
if [ "${EXACT:-$exact}" != 1 ]; then
  flags+=(--device-cache-route 8)
  [ "$budget" = 6g ] && dc=2850
fi
DC_MB=${DC_MB:-$dc} UBATCH=${UBATCH:-$ub} NLAYER=40 EXTRA_OV=per_layer_token_embd \
  scripts/up_gpu.sh "${MODEL:-qwen4}" "$port" "$tag" "${flags[@]}"
