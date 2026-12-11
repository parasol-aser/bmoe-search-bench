#!/usr/bin/env bash
# Download model files with resume and verify each against its sha256.
# usage: download_models.sh <model>...     models: qwen36 inkling inkling-gsq qwen38-q2 qwen38 qwen4 qwen4-q3 qwen4-iq2m
#                                          qwen4-iq2xxs qwen4-iq1m   (or: all-lowbit, all)
#   qwen36      Qwen3.6-35B-A3B Q4_K_M                 20.4 GB
#   inkling     Inkling 2 Mini IQ4_NL (ggml-org)        17.6 GB
#   inkling-gsq Inkling 2 Mini GSQ-RCO IQ3_S            11.4 GB
#   qwen38-q2   Qwen3.8-Flash-Next GSQ-RCO Q2_0         66.4 GB (2 files)
#   qwen38      Qwen3.8-Flash-Next UD-Q4_K_XL (unsloth) 111 GB (4 files)
#   qwen4       Qwen4-35B-A3B UD-Q4_K_M (unsloth)       35.2 GB (2 files; the second is the engram)
#   qwen4-q3 / qwen4-iq2m / qwen4-iq2xxs / qwen4-iq1m: the same model at UD-Q3_K_XL 19.4 GB, UD-IQ2_M 15.1 GB,
#               UD-IQ2_XXS 11.9 GB, UD-IQ1_M 10.8 GB, plus the same 11.5 GB engram (linked when already downloaded)
# Plain curl on purpose: an interrupted `hf download` left a file here that could not be resumed correctly.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
HF=https://huggingface.co
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | awk '{print $1}'; }
fetch() {  # fetch <dir> <url> <sha256>
  local dir=$1 url=$2 want=$3 f; f="$dir/$(basename "$url")"
  mkdir -p "$dir"
  if [ ! -f "$f" ]; then
    echo "downloading $(basename "$f")"
    # One curl per attempt, each resuming from the bytes already in $f.part (-C -). curl's own --retry is not
    # used: after a dropped connection its retry restarted the transfer and truncated a 4.4 GB .part to 0 bytes.
    local i ok=0
    for i in $(seq 1 "${FETCH_ATTEMPTS:-200}"); do
      if curl -L --fail --speed-limit 100000 --speed-time 60 -C - -sS -o "$f.part" "$url"; then ok=1; break; fi
      echo "  attempt $i stopped at $(wc -c < "$f.part" 2>/dev/null | tr -d ' ') bytes; resuming"
      sleep 5
    done
    [ "$ok" = 1 ] || { echo "download failed after $i attempts: $url (rerun to resume)"; exit 1; }
    mv "$f.part" "$f"
  fi
  echo "verifying   $(basename "$f")"
  local got; got=$(sha "$f")
  [ "$got" = "$want" ] || { echo "CHECKSUM MISMATCH for $f: got $got, want $want (delete it and rerun)"; exit 1; }
}
QWEN4_REV=85a51187d937d87d799be9a10fa30732ee31432c
QWEN4_ENGRAM_SHA=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
qwen4_quant() {  # qwen4_quant <dir> <quant> <sha256 of the first file>: the second file, the engram, is the same in
  # every quant, so an already downloaded one is hard-linked under the name the loader looks for
  local dir="$MODELS/$1" b="$HF/unsloth/Qwen4-35B-A3B-GGUF/resolve/$QWEN4_REV/$2" e; e="Qwen4-35B-A3B-$2-00002-of-00002.gguf"
  fetch "$dir" "$b/Qwen4-35B-A3B-$2-00001-of-00002.gguf" "$3"
  local have; have=$(ls "$MODELS"/qwen4*/Qwen4-35B-A3B-*-00002-of-00002.gguf 2>/dev/null | head -1)
  if [ ! -f "$dir/$e" ] && [ -n "$have" ]; then ln "$have" "$dir/$e" 2>/dev/null || cp "$have" "$dir/$e"; echo "engram linked from $have"; fi
  fetch "$dir" "$b/$e" "$QWEN4_ENGRAM_SHA"
}
one() {
  case $1 in
    qwen36) fetch "$MODELS/qwen36" "$HF/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/7878dc9a905c7c9379e5e8d6a1aa9affdd6839c5/Qwen3.6-35B-A3B-Q4_K_M.gguf" \
              671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7 ;;
    inkling) fetch "$MODELS/inkling2mini" "$HF/ggml-org/Inkling-2-Mini-GGUF/resolve/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-IQ4_NL.gguf" \
              cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4 ;;
    inkling-gsq) fetch "$MODELS/inkling2mini-gsq" "$HF/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
              8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb ;;
    qwen38-q2)
      local b="$HF/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/Q2_0"
      fetch "$MODELS/qwen38-gsq-q2_0" "$b/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf" 69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720
      fetch "$MODELS/qwen38-gsq-q2_0" "$b/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf" 316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113 ;;
    qwen38)
      local b="$HF/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q4_K_XL"
      fetch "$MODELS/qwen38-q4" "$b/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858
      fetch "$MODELS/qwen38-q4" "$b/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf" 45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4
      fetch "$MODELS/qwen38-q4" "$b/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf" 8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82
      fetch "$MODELS/qwen38-q4" "$b/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf" 5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36 ;;
    qwen4)
      local b="$HF/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M"
      fetch "$MODELS/qwen4" "$b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76
      fetch "$MODELS/qwen4" "$b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 ;;
    qwen4-q3)     qwen4_quant qwen4-q3 UD-Q3_K_XL 3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967 ;;
    qwen4-iq2m)   qwen4_quant qwen4-iq2m UD-IQ2_M 01099c649b59bf60a5560403b198c0b95267fa631393d108e8ad2580b130be38 ;;
    qwen4-iq2xxs) qwen4_quant qwen4-iq2xxs UD-IQ2_XXS 514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295 ;;
    qwen4-iq1m)   qwen4_quant qwen4-iq1m UD-IQ1_M 0e9808d380980e82a8bee74e3c5df7d009b0c2534d9649f277a6cb22d1e3a7bf ;;
    all-lowbit) one qwen36; one inkling-gsq; one qwen38-q2 ;;
    all) one qwen36; one inkling; one inkling-gsq; one qwen38-q2; one qwen38 ;;
    *) echo "unknown model $1"; exit 1 ;;
  esac
}
[ $# -gt 0 ] || { sed -n 2,13p "$0"; exit 1; }
for m in "$@"; do one "$m"; done
echo "models ok"; du -sh "$MODELS"/* 2>/dev/null
