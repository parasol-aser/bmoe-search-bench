#!/usr/bin/env bash
# Bring up one engine + its tool-call proxy + a memory sampler.
# usage: up.sh <model> <port> <cache_mb> <threads> <tag>
# The proxy listens on port+1000 (point the harnesses there); footprint samples go to logs/mem-<tag>-<time>.txt.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"; mkdir -p logs
name=$1; port=$2; cache=$3; threads=$4; tag=$5
nohup scripts/serve.sh "$name" "$port" "$cache" "$threads" > "logs/server-$tag.log" 2>&1 &
spid=$!
echo "$spid" > "logs/server-$tag.pid"
nohup python3 scripts/toolproxy.py --listen $((port+1000)) --upstream "http://127.0.0.1:$port" > "logs/proxy-$tag.log" 2>&1 &
echo $! > "logs/proxy-$tag.pid"
for i in $(seq 1 600); do
  grep -q 'phase=session-ready' "logs/server-$tag.log" && break
  kill -0 $spid 2>/dev/null || { echo "server died"; tail -5 "logs/server-$tag.log"; exit 1; }
  sleep 1
done
nohup scripts/memwatch.sh "$spid" "logs/mem-$tag-$(date +%H%M%S).txt" >/dev/null 2>&1 &
echo "up: $tag pid $spid proxy :$((port+1000))"
