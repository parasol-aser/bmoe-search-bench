# Sourced by every script. Override any of these in scripts/local.env (not committed) or the environment.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/scripts/local.env" ] && . "$ROOT/scripts/local.env"
: "${BMOE_DIR:=$ROOT/BigMoeOnEdge}"            # the engine checkout (setup_engine.sh clones it here)
: "${BMOE_BIN:=$BMOE_DIR/build/bin}"
: "${MODELS:=$ROOT/models}"
# Prefill threads: the performance cores (macOS), else every core.
: "${THREADS_BATCH:=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || getconf _NPROCESSORS_ONLN)}"
# Decode threads: the engine's planner measured 8 on the 24-core machine these runs were made on; half the
# performance cores is a reasonable start elsewhere (bmoe-cli -m MODEL --plan prints the measured pick).
: "${THREADS:=$(( THREADS_BATCH > 8 ? 8 : (THREADS_BATCH > 1 ? THREADS_BATCH / 2 : 1) ))}"

model_path() {  # model name -> first gguf file
  case $1 in
    qwen36)      echo "${QWEN36_GGUF:-$MODELS/qwen36/Qwen3.6-35B-A3B-Q4_K_M.gguf}" ;;
    inkling)     echo "${INKLING_GGUF:-$MODELS/inkling2mini/Inkling-2-Mini-IQ4_NL.gguf}" ;;
    inkling-gsq) echo "${INKLING_GSQ_GGUF:-$MODELS/inkling2mini-gsq/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf}" ;;
    qwen38)      echo "${QWEN38_GGUF:-$MODELS/qwen38-q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}" ;;
    qwen38-q2)   echo "${QWEN38_Q2_GGUF:-$MODELS/qwen38-gsq-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}" ;;
    qwen4)       echo "${QWEN4_GGUF:-$MODELS/qwen4/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}" ;;
    qwen4-q3)    echo "$MODELS/qwen4-q3/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" ;;
    qwen4-iq2m)  echo "$MODELS/qwen4-iq2m/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf" ;;
    qwen4-iq2xxs) echo "$MODELS/qwen4-iq2xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" ;;
    qwen4-iq1m)  echo "$MODELS/qwen4-iq1m/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf" ;;
    *) echo "unknown model: $1 (qwen36 | inkling | inkling-gsq | qwen38 | qwen38-q2 | qwen4 | qwen4-q3 | qwen4-iq2m | qwen4-iq2xxs | qwen4-iq1m)" >&2; return 1 ;;
  esac
}

cache_mb() {  # model name -> expert cache in MiB for the chosen PROFILE
  # cap16  : the engine process peaks at 14-16 GB (measured on a large machine; what the reported runs used)
  # real16 : for a machine that HAS 16 GB: leaves ~5 GB for the OS and the harness (not yet measured)
  case "${PROFILE:-cap16}:$1" in
    cap16:qwen36)       echo 11000 ;;  cap16:inkling)     echo 11000 ;;
    cap16:inkling-gsq)  echo 9200  ;;  cap16:qwen38)      echo 7000  ;;
    cap16:qwen38-q2)    echo 8500  ;;
    real16:qwen36)      echo 6500  ;;  real16:inkling)    echo 6500  ;;
    real16:inkling-gsq) echo 6500  ;;  real16:qwen38)     echo 2500  ;;
    real16:qwen38-q2)   echo 4000  ;;
    *) echo "no cache size for PROFILE=${PROFILE:-cap16} model=$1" >&2; return 1 ;;
  esac
}
