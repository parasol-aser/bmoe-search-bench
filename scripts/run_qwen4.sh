#!/usr/bin/env bash
# Qwen4-35B-A3B UD-Q4_K_M through SWE-Explore on the GPU expert cache (needs patches/ applied; Apple silicon, Metal).
# usage: run_qwen4.sh [route|exact]       default route. Runs resume: rerun the same command after an interruption.
#   route  the fastest setup measured (results: qwen4-route): routing for batches up to 8 tokens. EXPERIMENTAL, it
#          changes the answers: generation chooses among the experts already in the GPU cache
#   exact  the same setup without routing (results: qwen4-dcmtp): the model's own answers, about half the decode speed
# env: BUDGET=16g (default) or 6g, the memory setups of serve_qwen4.sh; MODEL=qwen4 (or a smaller quant: qwen4-q3,
#      qwen4-iq2m, qwen4-iq2xxs, qwen4-iq1m); LIMIT=N first N items (default: all 20 of SET); SET=subset20.json;
#      TAG=name of the run (default qwen4-<preset>); EXTRA_BODY=JSON added to every request (e.g.
#      '{"reasoning_effort": "low"}'); PORT=8788 (proxy on PORT+1000); DRAFT=MTP draft tokens (default 2; the runs
#      before qwen4-route-d2 used 3); DC_MB, LANES, UBATCH, CTX as in up_gpu.sh; MTP_DRAFT_VOCAB=98304 to try the
#      smaller MTP draft vocabulary (exact, experimental; patches/README.md)
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"; mkdir -p logs
preset=${1:-route}; tag=${TAG:-qwen4-$preset}; port=${PORT:-8788}
case $preset in
  route) exact=0 ;;
  exact) exact=1 ;;
  *) echo "unknown preset $preset (route | exact)"; exit 1 ;;
esac
# the engine's llama.cpp reads this experiment switch itself (patches/README.md)
[ -n "${MTP_DRAFT_VOCAB:-}" ] && export LLAMA_MTP_DRAFT_VOCAB=$MTP_DRAFT_VOCAB
EXACT=$exact scripts/serve_qwen4.sh "${BUDGET:-16g}" "$port" "$tag" || exit 1
export LIMIT=${LIMIT-} SET=${SET:-subset20.json}
echo "$(date '+%F %T') start $tag swe (${LIMIT:-all} of $SET, budget ${BUDGET:-16g}, $preset)" | tee -a logs/queue.log
scripts/bench.sh "$tag" $((port+1000)) swe > "logs/bench-$tag-swe.log" 2>&1
echo "$(date '+%F %T') done  $tag swe" | tee -a logs/queue.log
scripts/down.sh "$tag"
tail -4 "logs/bench-$tag-swe.log"
