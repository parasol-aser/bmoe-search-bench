#!/usr/bin/env bash
# Stop the engine and proxy of each tag. usage: down.sh <tag>...
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"
for t in "$@"; do kill $(cat logs/server-$t.pid logs/proxy-$t.pid 2>/dev/null) 2>/dev/null; done; sleep 2
