#!/usr/bin/env bash
# Bring up one engine in the GPU expert-cache setup + its tool-call proxy + a memory sampler (needs patches/ applied).
# usage: up_gpu.sh <model> <port> <tag> [extra engine flags...]
# Every layer runs on the GPU (Metal). The routed experts stay in the model file. The engine keeps the most-used ones in
# a GPU cache and reads a miss from the file straight into that cache. The host expert streamer is turned off through
# the API: the server has no command-line switch for that.
# env: DC_MB=10000  GPU expert cache in MiB      LANES=8   parallel cache-fill reads     UBATCH=4096  prompt batch
#      NLAYER=40    layers whose experts stay in the file (Qwen4: 40; the MTP block's experts load to the GPU)
#      EXTRA_OV     more tensor overrides, ';'-separated (Qwen4: per_layer_token_embd, the 2.6 GB engram table)
#      CTX=32768    context size
# The proxy listens on port+1000; the footprint samples go to logs/mem-<tag>-<time>.txt. Stop with down.sh <tag>.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"; mkdir -p logs
name=$1; port=$2; tag=$3; shift 3
M=$(model_path "$name"); [ -f "$M" ] || { echo "model file missing: $M" >&2; exit 1; }
ov=""
for ((i = 0; i < ${NLAYER:-40}; i++)); do ov="${ov:+$ov;}blk\\.$i\\.ffn_(up|down|gate_up|gate)_(ch|)exps"; done
[ -n "${EXTRA_OV:-}" ] && ov="${ov:+$ov;}$EXTRA_OV"
log="logs/server-$tag.log"
nohup "$BMOE_BIN/bmoe-server" --no-auto --chat-only --port "$port" --data-dir "$ROOT/server-data/$tag" --models-dir "$MODELS" \
  -m "$M" --ctx-size "${CTX:-32768}" --no-overlap --cache-mb 0 --ubatch "${UBATCH:-4096}" --threads "$THREADS" \
  --threads-batch "$THREADS_BATCH" --gpu-layers 99 --devices all --tensor-overrides "$ov" --device-cache-mb "${DC_MB:-10000}" \
  --device-cache-fill-lanes "${LANES:-8}" --device-cache-read-ahead 8 "$@" > "$log" 2>&1 &
spid=$!; echo "$spid" > "logs/server-$tag.pid"
api() { curl -s --max-time 5 "http://127.0.0.1:$port$1" "${@:2}"; }
until api /api/info | grep -q '"state"'; do kill -0 $spid 2>/dev/null || { echo "server died"; tail -5 "$log"; exit 1; }; sleep 1; done
while api /api/info | grep -q '"state":"loading"'; do sleep 1; done
api /api/config -X PUT -H 'Content-Type: application/json' -d '{"values": {"moe-stream": false}}' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if d['valid'] else 'config rejected: %s' % d)"
api /api/session/load -X POST -H 'Content-Type: application/json' -d '{}' -o /dev/null
sleep 1
for i in $(seq 1 900); do api /api/info | grep -q '"state":"loading"' || break; sleep 1; done
api /api/info | grep -q '"state":"ready"' || { echo "load failed:"; api /api/info | cut -c1-500; echo; kill $spid; exit 1; }
grep -iE 'bmoe: .*device expert cache' "$log" | tail -2 | cut -c1-200 || true
nohup python3 scripts/toolproxy.py --listen $((port+1000)) --upstream "http://127.0.0.1:$port" > "logs/proxy-$tag.log" 2>&1 &
echo $! > "logs/proxy-$tag.pid"
for i in $(seq 1 30); do  # until the proxy answers (any HTTP status)
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$((port+1000))/")" != 000 ] && break; sleep 0.5; done
nohup scripts/memwatch.sh "$spid" "logs/mem-$tag-$(date +%H%M%S).txt" >/dev/null 2>&1 &
echo "up: $tag pid $spid proxy :$((port+1000))"
