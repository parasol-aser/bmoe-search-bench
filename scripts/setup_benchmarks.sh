#!/usr/bin/env bash
# Set up SWE-Explore. Usage: setup_benchmarks.sh [swe]
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
HFD=https://huggingface.co/datasets
get() { [ -f "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fL --retry 5 -sS -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
pin() {  # pin <dir> <url> <commit>: clone a third-party repo at an exact commit
  [ -d "$1/.git" ] || git clone "$2" "$1"
  git -C "$1" checkout -q "$3"
}

setup_swe() {
  cd "$ROOT/swe-explore"
  [ -x .venv/bin/python ] || uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python pyarrow
  pin third_party/official-code https://github.com/Qiushao-E/SWE-Explore-Bench.git 5602f031f2d9562d0a805f83402b536e831a5a11
  get "$HFD/SWE-Explore-Bench/SWE-Explore-Bench/resolve/bdb0ae45d7c337d9e1dc3ebfe2a0af6bc7c1fbd9/bench.final.public.jsonl" data/bench.final.public.jsonl
  get "$HFD/princeton-nlp/SWE-bench_Verified/resolve/c104f840cc67f8b6eec6f759ebc8b2693d585d4a/data/test-00000-of-00001.parquet" data/sources/verified.parquet
  get "$HFD/SWE-bench/SWE-bench_Multilingual/resolve/846e647b9f33c0b51b739d005d13d85493c9af09/data/test-00000-of-00001.parquet" data/sources/multilingual.parquet
  get "$HFD/ScaleAI/SWE-bench_Pro/resolve/2d52cb3df914a3fcf80c7f66738b3a88ae37fc50/data/v1/test-00000-of-00001.parquet" data/sources/pro_v1.parquet
  # --no-sizes: the GitHub repo-size lookup only feeds make_subset.py, and the subset files ship with this folder
  [ -f data/instances.jsonl ] || .venv/bin/python prepare_data.py --no-sizes
  .venv/bin/python fetch_subset_repos.py --instances "${SWE_SET:-subset20.json}"   # ~0.4 GB for the 20, 1.0 GB for subset.json
  .venv/bin/python test_harness.py
  .venv/bin/python score_explore.py --oracle --instances "${SWE_SET:-subset20.json}" | sed -n 1,6p   # ground truth scored as a prediction
}

if [ "$#" -gt 1 ] || [ "${1-swe}" != swe ]; then
  echo "usage: setup_benchmarks.sh [swe]" >&2
  exit 2
fi
setup_swe
echo "benchmarks ok"
