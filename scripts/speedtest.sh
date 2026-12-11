#!/usr/bin/env bash
# Decode speed on a running engine: one short prompt, 300 greedy tokens, N times (the first warms the cache).
# usage: speedtest.sh <port> [N=3]      prints tok/s, the MTP draft statistics and an md5 of the answer
# Same md5 across two engine builds = the same answer (the exact optimizations must keep it; routing changes it).
set -euo pipefail
port=$1; n=${2:-3}
body='{"model":"x","max_tokens":300,"temperature":0,"think":false,"messages":[{"role":"user","content":"Explain how binary search works and why it is O(log n), in about 250 words."}]}'
read -r -d '' parse <<'PY' || true
import json, sys, hashlib
d = json.load(sys.stdin)
s = d.get("bmoe", {}).get("summary", {})
m = d["choices"][0]["message"]
txt = str(m.get("reasoning_content")) + str(m.get("content"))
dr = s.get("mtp_drafted") or 0
ac = s.get("mtp_accepted") or 0
line = "decode %6.1f tok/s" % s.get("tok_s", 0)
if dr:
    # tok_s leaves the drafting time out: the rate by the clock adds it back
    wall = 1.0 / (1.0 / s["tok_s"] + s.get("mtp_draft_s_tok", 0)) if s.get("tok_s") else 0
    line += " (with draft time %5.1f)  drafted %d accepted %d (%.0f%%), draft %.2f ms/token" % (wall, dr, ac, 100.0 * ac / dr, 1000 * s.get("mtp_draft_s_tok", 0))
print(line + "  md5 " + hashlib.md5(txt.encode()).hexdigest()[:8])
PY
for i in $(seq 1 "$n"); do
  curl -s --max-time 600 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" | python3 -c "$parse"
done
