#!/usr/bin/env bash
# Clone BigMoeOnEdge at the version the reported runs used (v0.51.0), apply patches/, build. Needs git, cmake, a C++ compiler.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
ENGINE_COMMIT=8633dd61e03e707e75f3b04d9667f01b938d395a   # chore(release): 0.51.0
if [ ! -d "$BMOE_DIR/.git" ]; then
  git clone https://github.com/Helldez/BigMoeOnEdge.git "$BMOE_DIR"
  git -C "$BMOE_DIR" checkout "$ENGINE_COMMIT"
fi
# Fetch only the pinned submodule commits (--depth 1), retrying: a full clone of the llama.cpp fork failed
# repeatedly on a flaky connection ("fetch-pack: invalid index-pack output"); the shallow fetch went through.
ok=0
for i in 1 2 3 4 5; do
  if git -C "$BMOE_DIR" -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 \
       submodule update --init --recursive --depth 1; then ok=1; break; fi
  echo "submodule fetch attempt $i failed; retrying"
  # clear what a broken clone left behind: only submodules still not checked out ('-' in status) are touched
  git -C "$BMOE_DIR" submodule status | awk '/^-/{print $2}' | while read -r p; do
    [ -n "$p" ] && rm -rf "${BMOE_DIR:?}/.git/modules/$p" && mkdir -p "$BMOE_DIR/$p" && find "$BMOE_DIR/$p" -mindepth 1 -delete
  done
  sleep 5
done
[ "$ok" = 1 ] || { echo "could not fetch the engine's submodules; rerun to retry"; exit 1; }
# The speed work of this repo (patches/README.md): applied once, skipped when already in the tree. NO_PATCHES=1 builds
# the engine exactly as released.
apply_patch() {  # apply_patch <git dir> <patch>
  if git -C "$1" apply --check -R "$2" 2>/dev/null; then echo "patch already applied: $(basename "$2")"
  elif git -C "$1" apply --check "$2" 2>/dev/null; then git -C "$1" apply "$2" && echo "patch applied: $(basename "$2")"
  else
    # an earlier version of the patch is in the tree: keep what is there as a diff, go back to the pinned commit, apply
    mkdir -p "$ROOT/logs"; local keep; keep="$ROOT/logs/replaced-$(basename "$2" .patch)-$(date +%Y%m%d-%H%M%S).diff"
    git -C "$1" diff --ignore-submodules > "$keep"
    git -C "$1" diff --ignore-submodules --name-only -z | xargs -0 git -C "$1" checkout --
    git -C "$1" apply "$2" && echo "patch replaced an earlier version: $(basename "$2") (the old changes: $keep)"
  fi
}
if [ "${NO_PATCHES:-0}" != 1 ]; then
  apply_patch "$BMOE_DIR/third_party/llama.cpp" "$ROOT/patches/llama.cpp.patch"
  apply_patch "$BMOE_DIR" "$ROOT/patches/bigmoeonedge.patch"
fi
( cd "$BMOE_DIR" && scripts/build-host.sh )
"$BMOE_BIN/bmoe-cli" --version
"$BMOE_BIN/bmoe-server" --version
