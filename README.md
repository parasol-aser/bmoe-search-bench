# Qwen4-35B-A3B on Apple silicon

Run the 35.2 GB, 4-bit Qwen4-35B-A3B model locally with BigMoeOnEdge and measure how well it locates
code for a reported issue. The engine runs every layer on Metal and loads routed experts from the model
file into a GPU cache. Two presets trade cache size for speed.

On an M4 Max with 36 GB of unified memory, the `16g` preset averaged **42.5 seconds per issue** on a
20-item SWE-Explore subset and peaked at **14 GB** of engine memory. The `6g` preset averaged
**87.4 seconds per issue** and peaked at **6,119 MiB**. Both measurements exclude the macOS file cache.
See the [benchmark results](#results) for scores and the [engine patches](patches/README.md) for changes
to [BigMoeOnEdge v0.51.0](https://github.com/Helldez/BigMoeOnEdge).

## Setup from scratch

Use an Apple-silicon Mac with a fast SSD and about 40 GB of free disk space. The model takes 35.2 GB,
the engine build about 2 GB, and the benchmark about 0.6 GB. Testing used macOS 26. Machines with
8 or 16 GB of total memory remain untested. See [what the limit means](#what-the-limit-means).

Install the Xcode command-line tools (`xcode-select --install`). Setup also uses `curl`, Python 3.9 or
later, CMake, and [uv](https://docs.astral.sh/uv/). With Homebrew, use `brew install cmake uv`.

```bash
git clone https://github.com/parasol-aser/bmoe-search-bench.git
cd bmoe-search-bench

scripts/setup_engine.sh          # Clone, patch, and build the engine (about 10 minutes)
scripts/download_models.sh qwen4 # Download both model files and verify their SHA-256 hashes
scripts/setup_benchmarks.sh swe  # Prepare SWE-Explore and fetch the 20 test repositories
```

Run all commands from the repository root. Model downloads resume after an interruption. To use custom
storage paths, set them in `scripts/local.env` before setup.

```bash
BMOE_DIR=/path/to/BigMoeOnEdge
MODELS=/path/to/models
```

## Serve the model

Choose one preset. Both use the same ports by default.

```bash
scripts/serve_qwen4.sh 16g
```

For the smaller footprint, use `scripts/serve_qwen4.sh 6g`. To switch presets, stop the active one
first with `scripts/down.sh qwen4-16g` or `scripts/down.sh qwen4-6g`.

Loading takes about a minute. The script returns once the server is ready and prints
`up: qwen4-16g pid … proxy :9788`. The server keeps running in the background. It has an OpenAI-compatible chat
endpoint on port 9788:

```bash
curl -s http://127.0.0.1:9788/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4", "temperature": 0, "max_tokens": 512, "reasoning_effort": "low",
  "messages": [{"role": "user", "content": "Write a Python function that reverses a linked list."}]}'
```

The answer is in `choices[0].message.content`, its reasoning in `reasoning_content`. Requests with `tools` get
standard `tool_calls` back. `reasoning_effort` is `low`, `high` (the model's default) or `xhigh`, and
`"think": false` turns reasoning off.

```bash
scripts/speedtest.sh 8788 3                                 # decode speed: the same short prompt 3 times
tail -1 "$(ls -t logs/mem-qwen4-16g-[0-9]*.txt | head -1)"  # time, footprint with unit suffix, resident memory (MiB)
scripts/down.sh qwen4-16g                                   # stop the server (qwen4-6g for the 6g one)
```

Options: `scripts/serve_qwen4.sh <16g|6g> [port] [name]`, with defaults 8788 and `qwen4-<16g|6g>`. The chat endpoint
is on port + 1000, and `scripts/down.sh <name>` stops it. Logs are in `logs/server-<name>.log`.

### The two setups

| Setting or measurement | `16g` | `6g` |
|---|---|---|
| Engine memory, measured peak | 14 GB | 6,119 MiB |
| GPU expert cache | 10000 MiB (about half the experts) | 2900 MiB (15%) |
| Cache-aware routing | on | off |
| Decode, short prompt (`speedtest.sh`) | 80-100 tok/s | 40-50 tok/s |
| Decode, long agent conversations | 87 tok/s | 25 tok/s |
| SWE-Explore, time per item (effort low) | 42.5 s | 87.4 s |
| Prompt batch, short prompts, prefetch staging | 4096, from the cache, 1024 MiB | 2048, on the CPU, 128 MiB |

Both use the model's MTP head to draft 2 tokens per step, a 32k context and greedy decoding.

**Cache-aware routing** (`--device-cache-route 8`, experimental) makes generation choose among the experts already in
the GPU cache. When the model wants an expert that isn't cached, the next-best cached one stands in, and the wanted one is read in
the background for later. This doubles decode speed, and it changes the answers. At 16 GB the cache holds about half the experts, about 4%
of choices are replaced, and the benchmark scores stay the same. At 6 GB it holds 15%, and answers get visibly worse.
The first answer after startup, for example, wrote `self value = value` for `self.value = value`. So `6g` runs
without routing: the model's own answers, at half the speed. `EXACT=1` turns routing off for `16g` and `EXACT=0` on
for `6g` (it then uses a 2850 MiB cache to stay under 6 GB).

Without routing the answers do not depend on the cache: `speedtest.sh` prints the same md5, `98216880`, at 16 GB and
6 GB on the M4 Max. Another GPU family may round differently and print a different md5, but it should be the same
each time.

### What the limit means

The presets target the engine’s physical footprint, shown in Activity Monitor’s Memory column. macOS
accounts separately for reclaimable pages from the mapped model file. On the 36 GB test machine, the
file cache served many expert reads from memory. On a smaller Mac, more reads may reach the SSD,
which can slow prompts.

The `6g` preset uses about 3.2 GB outside the expert cache. This includes 650 MiB of compute buffers,
540 MiB of context and recurrent state at 32k tokens, 1,024 MiB for the MTP head’s experts, and
prefetch staging.

For another limit, set the cache with `DC_MB`, for example `DC_MB=4900 scripts/serve_qwen4.sh 6g` for about
8 GB. Check the peak in `logs/mem-<name>-*.txt` (second column).

## Run the benchmark

[SWE-Explore](https://arxiv.org/abs/2606.07297) gives the model an issue and a repository checkout, and tools to search it: `grep`, `find_files`,
`list_dir`, `read_file`. The model submits the regions of code the issue is about, and the benchmark's own
evaluator scores them. The runs here use 20 items: 5 from SWE-bench Verified, 5 from Pro and 10 from Multilingual,
in ten languages.

```bash
# 16 GB, routing, effort low: about 15 minutes for the 20 items
TAG=q4-16g EXTRA_BODY='{"reasoning_effort": "low"}' scripts/run_qwen4.sh route

# 6 GB, no routing, effort low: about 30 minutes
TAG=q4-6g BUDGET=6g EXTRA_BODY='{"reasoning_effort": "low"}' scripts/run_qwen4.sh exact

python3 scripts/report.py q4-16g q4-6g          # the scores side by side
```

`run_qwen4.sh` starts the server, runs and scores the benchmark, and stops the server. It ends by printing where the
scores were written. `report.py` prints them as a table, with speeds and peak memory. A run resumes where it stopped: after an interruption, run the same command again. `LIMIT=2` runs
only the first 2 items, which makes a quick end-to-end check.

| Option | Default | Purpose |
|---|---|---|
| preset (argument) | `route` | `route` with cache-aware routing, `exact` without |
| `BUDGET` | `16g` | `16g` or `6g`, the setups of `serve_qwen4.sh` |
| `TAG` | `qwen4-<preset>` | the run's name: results in `swe-explore/runs/<TAG>/` |
| `EXTRA_BODY` | none | JSON added to every request, e.g. `'{"reasoning_effort": "low"}'` |
| `LIMIT` | all 20 | only the first N items |
| `SET` | `subset20.json` | `subset20b.json`: a second set of 20 items. Fetch its repositories first: `(cd swe-explore && .venv/bin/python fetch_subset_repos.py --instances subset20b.json)` |
| `MODEL` | `qwen4` | a smaller file, after `download_models.sh` of the same name: `qwen4-q3`, `qwen4-iq2m`, `qwen4-iq2xxs`, `qwen4-iq1m` |
| `DC_MB`, `UBATCH`, `DRAFT` | per budget | the expert cache in MiB, the prompt batch, MTP draft tokens |

The agent gets 15 turns, then a forced submit, and 1,024 new tokens per turn with thinking on. Scores are on the
top 5 submitted regions. [`swe-explore/README.md`](swe-explore/README.md) has the protocol.

Each run writes predictions, transcripts, scores, and a summary to `swe-explore/runs/<TAG>/`.
The `logs/` directory holds benchmark progress (`bench-<TAG>-swe.log`), per-response engine timings
(`server-<TAG>.log`), and memory samples taken every two seconds (`mem-<TAG>-*.txt`).

## Results

Apple M4 Max (36 GB), the 20 items of `subset20.json`, current patches unless noted. HitFile is the share of
relevant files found. F1 scores the submitted line regions against the true ones. nDCG@500 scores how the regions
are ranked. On this small subset, repeated runs differed by about 0.02 in F1 and 0.05 in HitFile,
with larger swings at 6 GB when routing was enabled.

| Setup | Effort | HitFile | F1 | nDCG@500 | Submitted | Turns | Time per item | Peak memory |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `16g`, routing | low | 0.729 | 0.252 | 0.949 | 20 | 9.2 | **42.5 s** | 14 GB |
| `16g`, routing | high | 0.687 | 0.243 | — | 19, 1 forced | 9.6 | 46.6 s | 14 GB |
| `16g`, no routing (earlier patches, 3 drafts) | high | 0.715 | 0.259 | — | 20 | 9.7 | 70.3 s | 14 GB |
| `6g`, no routing | low | **0.741** | 0.239 | 0.940 | 20 | 9.3 | 87.4 s | 6,119 MiB |
| `6g` with routing (2900 MiB cache) | low | 0.573 | 0.168 | 0.899 | 20 | 9.3 | 44.4 s | 6,146 MiB |
| released engine, `16g` cache, no routing | high | 0.662 | 0.229 | 0.882 | 19, 1 none | 9.8 | 119.2 s | 13 GB |

- **16 GB.** Routing doubles decode speed with no measurable loss: about 4% of the expert choices are replaced,
  mostly by the router's own 9th or 10th choice. Effort `low` is about 10% faster than `high`, and its scores are
  within noise.
- **6 GB.** Without routing the scores are those of 16 GB, at half the speed. Decode slows to 25 tok/s on long
  conversations, because most experts miss the cache and each miss is read while the GPU waits. With routing it is
  as fast as 16 GB, but HitFile drops to 0.57.
- **The released engine** (v0.51.0 with only the Qwen4 tokenizer line, which it needs to load the model) took
  119.2 s per item: prompts at 229 tok/s, decode 24.5 tok/s. With the same cache and effort, the patched engine
  with routing takes 46.6 s (450 and 85 tok/s), 2.6x faster per item. [`patches/README.md`](patches/README.md) lists the changes.

### Additional experiments

- **A second set of 20 items** (`subset20b.json`) gave about the same F1 (0.27 for both efforts at 16 GB) and a
  lower HitFile (0.58-0.62).
- **Smaller files are not better.** Q3_K_XL tied Q4_K_M on the first set and lost on the second (worse on 14 of 20
  items). The IQ2 and IQ1 files fit the cache whole, but they decode about 25% slower on Metal and search longer.
- **Below 6 GB:** at 4 GB (2300 MiB cache, no MTP, routing, measured before the read-ahead fix in `patches/`) the
  searches got much worse (F1 0.14) and took 121 s per item.

## Troubleshooting

- **`server died` or `load failed`:** read the end of `logs/server-<name>.log`. "data is not within the file bounds"
  means a truncated model file: run `scripts/download_models.sh qwen4` again, which checks and resumes it.
- **`unknown model` or `model file missing`:** the model is not in `models/qwen4/` (or in `$MODELS`); see step 2.
- **The port is in use:** a server from an earlier run is still up. `scripts/down.sh <name>` stops it, and
  `lsof -i :8788` shows what holds the port.
- **A tool call appears inside `content`:** the request went to the engine's port (8788), not the chat endpoint
  (9788).
- **Memory above the limit:** lower the cache with `DC_MB=<MiB>`. Everything other than the cache is about 3.2 GB
  at `6g` and 4 GB at `16g`.
- **A run stopped part-way:** run the same command again. It resumes at the first unfinished item.
- **`setup_engine.sh` failed to fetch the submodules:** rerun it. The llama.cpp fork is large, and the script
  retries with shallow fetches.
