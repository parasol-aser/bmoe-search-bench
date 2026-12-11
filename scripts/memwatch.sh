#!/usr/bin/env bash
# Sample a process's memory every ~2 s: "epoch_s footprint rss_mib".
# macOS: footprint is the physical footprint (Activity Monitor's "Memory"). Linux: RssAnon+RssShmem, in MiB.
pid=$1; out=$2
while kill -0 "$pid" 2>/dev/null; do
  if [ "$(uname)" = Darwin ]; then
    fp=$(top -l 1 -pid "$pid" -stats mem | tail -1)
  else
    fp=$(awk '/RssAnon|RssShmem/ {s+=$2} END {printf "%.0fM", s/1024}' /proc/$pid/status 2>/dev/null)
  fi
  rss=$(ps -o rss= -p "$pid" | awk '{printf "%.0f", $1/1024}')
  echo "$(date +%s) $fp $rss" >> "$out"; sleep 2
done
