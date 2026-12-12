# Qwen4-35B-A3B on Apple silicon

Run the 35.2 GB, 4-bit Qwen4-35B-A3B model locally with BigMoeOnEdge and measure how well it locates
code for a reported issue. The engine runs every layer on Metal and loads routed experts from the model
file into a GPU cache. Two presets trade cache size for speed.

On an M4 Max with 36 GB of unified memory, the `16g` preset with the opt-in
**[focused-7 agent](#focused-7-agent-opt-in) (`FOCUSED=1`) takes about 21–23 seconds per issue**, peaking at
**15 GB** of engine memory: 21.3 s and 23.1 s on two 20-item SWE-Explore sets, and 23.4 s on 20 ContextBench items.
That is about 43% faster than the standard 15-turn agent, with F1 on par on SWE-Explore and about 0.03 lower on
ContextBench. The engine **processes prompts at about 510–545 tokens per second** across an agent's turns, most of
them short additions to a cached conversation, and **up to about 850 tokens per second** on long prompts. It
**generates about 95 tokens per second**, as the server reports it, excluding the time the MTP head spends drafting.
The standard agent averaged 35.6 seconds per issue at `16g`. The `6g` preset averaged 87.4 seconds per issue and
peaked at 6,119 MiB. Both memory figures exclude the macOS file cache.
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
| Engine memory, measured peak | 15 GB (14,970 MiB) | 6,119 MiB |
| GPU expert cache | 10900 MiB (about half the experts) | 2900 MiB (15%) |
| Cache-aware routing | on | off |
| Decode, short prompt (`speedtest.sh`) | 80-100 tok/s | 40-50 tok/s |
| Decode, long agent conversations | 87 tok/s | 25 tok/s |
| SWE-Explore, time per item (effort low) | 35.6 s | 87.4 s |
| Prompt batch, short prompts, prefetch staging | 4096, from the cache, 1024 MiB | 2048, on the CPU, 128 MiB |

Both use the model's MTP head to draft 2 tokens per step, a 32k context and greedy decoding. `16g` also keeps
the KV cache in 16 bits and takes prompts in calls of 4096 tokens (`--batch 4096`), which frees about 900 MiB
for the expert cache.

**Cache-aware routing** (`--device-cache-route 8`, experimental) makes generation choose among the experts already in
the GPU cache. When the model wants an expert that isn't cached, the next-best cached one stands in, and the wanted one is read in
the background for later. This doubles decode speed, and it changes the answers. At 16 GB the cache holds about half the experts, about 4%
of choices are replaced, and the benchmark scores stay the same. At 6 GB it holds 15%, and answers get visibly worse.
The first answer after startup, for example, wrote `self value = value` for `self.value = value`. So `6g` runs
without routing: the model's own answers, at half the speed. `EXACT=1` turns routing off for `16g` and `EXACT=0` on
for `6g` (it then uses a 2850 MiB cache to stay under 6 GB).

**Buffered reads** (`BUFFERED_READS=1`, opt-in) let macOS keep the expert reads of the first quarter of the layers
in its file cache, so a repeated miss there comes from RAM instead of the SSD. Prompts were about 14% faster on the
20 items (622 against 545 tok/s, about 2 s per item), with the same answers. That memory, up to about 5 GB, is
reclaimable and is not in the engine footprint measured here, so the machine uses more than the budget says.
`WIDE_PREFETCH_MB` and `SMALL_PREFILL` override the staging buffers and the short-prompt cutoff.

Without routing the answers do not depend on the cache size: `speedtest.sh` printed the same md5, `98216880`, at
16 GB and 6 GB on the M4 Max with an 8-bit KV cache. `16g` now keeps the KV cache in 16 bits, which changes the
answer: `EXACT=1` at 16 GB prints `7e289e1a`. Another GPU family may round differently and print a different md5, but it should be the same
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

# opt-in focused-7 agent at 16 GB: about 8 minutes (see Results)
TAG=q4-16g-f7 FOCUSED=1 EXTRA_BODY='{"reasoning_effort": "low"}' scripts/run_qwen4.sh route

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
| `FOCUSED` | off | `1`: the focused-7 agent: `FOCUSED_SEARCH=1 MAX_TURNS=7 TOOL_OUTPUT_CHARS=2400` |
| `FOCUSED_SEARCH`, `MAX_TURNS`, `TOOL_OUTPUT_CHARS` | off, 15, 3000 | a system prompt for scoped searches and short reads; the turn limit; the tool-output limit (with `FOCUSED_SEARCH`) |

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
| `16g`, routing | low | 0.744 | 0.246 | 0.951 | 20 | 9.2 | **35.6 s** | 15 GB |
| `16g`, routing, before the attention and convolution kernels and the bigger cache | low | 0.729 | 0.252 | 0.949 | 20 | 9.2 | 42.5 s | 14 GB |
| `16g`, routing, n-gram drafts (`NGRAM=1`, two runs) | low | 0.690 | 0.213 | 0.964 | 20 | 8.2–8.7 | 33.4–37.4 s | 15 GB |
| `16g`, routing | high | 0.687 | 0.243 | — | 19, 1 forced | 9.6 | 46.6 s | 14 GB |
| `16g`, no routing (earlier patches, 3 drafts) | high | 0.715 | 0.259 | — | 20 | 9.7 | 70.3 s | 14 GB |
| `6g`, no routing | low | **0.741** | 0.239 | 0.940 | 20 | 9.3 | 87.4 s | 6,119 MiB |
| `6g` with routing (2900 MiB cache) | low | 0.573 | 0.168 | 0.899 | 20 | 9.3 | 44.4 s | 6,146 MiB |
| released engine, `16g` cache, no routing | high | 0.662 | 0.229 | 0.882 | 19, 1 none | 9.8 | 119.2 s | 13 GB |

- **Faster `16g`.** A new attention kernel for Qwen4's sparse layers, a convolution kernel for single-token steps,
  and a 900 MiB bigger expert cache bring the time per item from 42.5 to 35.6 s, with the same turns and scores
  within noise. N-gram drafts make each turn faster still, but in two runs the model took fewer turns and found
  fewer regions (F1 0.21), so they are off unless `NGRAM=1`.
- **16 GB.** Routing doubles decode speed with no measurable loss: about 4% of the expert choices are replaced,
  mostly by the router's own 9th or 10th choice. Effort `low` is about 10% faster than `high`, and its scores are
  within noise.
- **6 GB.** Without routing the scores are those of 16 GB, at half the speed. Decode slows to 25 tok/s on long
  conversations, because most experts miss the cache and each miss is read while the GPU waits. With routing it is
  as fast as 16 GB, but HitFile drops to 0.57.
- **The released engine** (v0.51.0 with only the Qwen4 tokenizer line, which it needs to load the model) took
  119.2 s per item: prompts at 229 tok/s, decode 24.5 tok/s. With the same cache and effort, the patched engine
  with routing takes 46.6 s (450 and 85 tok/s), 2.6x faster per item. [`patches/README.md`](patches/README.md) lists the changes.

### Focused-7 agent (opt-in)

`FOCUSED=1` changes the agent, not the engine: a system prompt that asks for about six turns, scoped searches,
30-50-line reads and grouped lookups, a 7-turn limit and tool outputs cut at 2,400 characters. Same `16g` engine,
effort low, 15 GB peak. It is not comparable to the rows above as an engine speed.

| Items | Setup | HitFile | F1 | nDCG@500 | Forced | Turns | Time per item |
|---|---|---:|---:|---:|---:|---:|---:|
| `subset20.json` | standard | 0.744 | 0.246 | 0.951 | 0 | 9.2 | 35.6 s |
| `subset20.json` | focused-7, two runs | 0.628-0.663 | 0.219-0.257 | 0.954-0.956 | 3-4 | 6.3-6.4 | 21.3 s |
| `subset20b.json` | standard | 0.535 | 0.246 | 0.888 | 1 | 9.2 | 40.3 s |
| `subset20b.json` | focused-7 | 0.549 | 0.274 | 0.901 | 1 | 6.3 | 23.1 s |

Over the 40 items it is about 43% faster (22 against 38 s per item) with F1 on par (0.256 against 0.246) and
HitFile about 0.04 lower (0.60 against 0.64), most of it on the first set, where the prompt was written. Up to 4
of 20 items reach the 7-turn limit.

### Additional experiments

- **A second set of 20 items** (`subset20b.json`) gave about the same F1 (0.27 for both efforts at 16 GB) and a
  lower HitFile (0.58-0.62).
- **Smaller files are not better.** Q3_K_XL tied Q4_K_M on the first set and lost on the second (worse on 14 of 20
  items). The IQ2 and IQ1 files fit the cache whole, but they decode about 25% slower on Metal and search longer.
- **Below 6 GB:** at 4 GB (2300 MiB cache, no MTP, routing, measured before the read-ahead fix in `patches/`) the
  searches got much worse (F1 0.14) and took 121 s per item.

### ContextBench (local, not in the repository)

A second benchmark, run with the same agent: 20 items of the ContextBench verified subset (7 SWE-bench Verified,
6 Multi-SWE-bench, 5 SWE-PolyBench, 2 SWE-bench Pro), scored at line level against ContextBench's gold context
spans. Its folder `contextbench/` holds the items, gold spans, repository checkouts and scripts (`run_cb.sh`,
`score_cb.py`). It is gitignored because it contains the answers; copy it in place to run these commands.

```bash
# standard agent (15 turns), 16 GB, effort low: about 14 minutes
tag=qwen4-16g-cb
caffeinate -ims bash -c '
  EXACT=0 scripts/serve_qwen4.sh 16g 8788 '"$tag"' || exit 1
  contextbench/run_cb.sh '"$tag"' 9788 --max-turns 15 --max-tokens-per-turn 1024 \
    --ctx-budget-tokens 28000 --extra-body "{\"reasoning_effort\": \"low\"}"
  scripts/down.sh '"$tag"'
'

# focused-7 agent: about 8 minutes
tag=qwen4-16g-cb-focused7
caffeinate -ims bash -c '
  EXACT=0 scripts/serve_qwen4.sh 16g 8788 '"$tag"' || exit 1
  contextbench/run_cb.sh '"$tag"' 9788 --max-turns 7 --focused-search --tool-output-chars 2400 \
    --max-tokens-per-turn 1024 --ctx-budget-tokens 28000 --extra-body "{\"reasoning_effort\": \"low\"}"
  scripts/down.sh '"$tag"'
'
```

`caffeinate -ims` keeps the Mac awake: a run that sleeps under it has wrong times (the agent's clock stops, the
engine's does not). Engine options such as `DC_MB=11300` go before `scripts/serve_qwen4.sh` inside the quotes.
`run_cb.sh` prints the scores; results go to `contextbench/runs/<tag>/` (per item in `cb_scores.json`), the agent
log to `logs/cb-<tag>.log`. Use a new tag per run: runs resume.

| Setup | Line F1 | Line recall | Line precision | File recall | Spans hit | Forced | Turns | Time per item |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 0.371 | 0.492 | 0.495 | 0.717 | 0.678 | 0 | 8.6 | 41.3 s |
| focused-7, two runs | 0.333-0.346 | 0.458-0.485 | 0.446-0.452 | 0.657-0.695 | 0.622-0.636 | 0-2 | 6.2-6.5 | 23.4 s |

Focused-7 is 43% faster here too (prompts 5,400 against 7,500 tokens per item, 976 against 2,000 generated), for
about 0.03 less F1, mostly on SWE-bench Verified (0.37-0.41 against 0.50). Multi-SWE-bench is weak with both
(F1 0.14-0.18): the right files, but regions too wide. The first focused-7 run slept and has no valid time.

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
