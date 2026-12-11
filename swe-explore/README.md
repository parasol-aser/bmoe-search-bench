# SWE-Explore harness for local models

Runs the **SWE-Explore** benchmark (arXiv 2606.07297, "SWE-Explore: Benchmarking How Coding
Agents Explore Repositories") against any OpenAI-compatible chat-completions endpoint with
tool calling, and scores the result with the benchmark's own evaluator.

Task: given a repository snapshot and an issue, return a ranked list of code regions
(file + inclusive line range). The regions are scored against line-level ground truth.

## Where everything came from

| What | Source | Pinned at | Local path |
| --- | --- | --- | --- |
| Paper | https://arxiv.org/abs/2606.07297 | v1 | `paper/paper.pdf` |
| Official code (evaluator, explorers) | https://github.com/Qiushao-E/SWE-Explore-Bench (MIT) | `5602f03` (2026-08-23) | `third_party/official-code/` |
| Benchmark | https://huggingface.co/datasets/SWE-Explore-Bench/SWE-Explore-Bench (CC BY-NC-ND 4.0), file `bench.final.public.jsonl` | `bdb0ae4` | `data/bench.final.public.jsonl` |
| Issue text + base commit, Verified | `princeton-nlp/SWE-bench_Verified` (test) | `c104f84` | `data/sources/verified.parquet` |
| Issue text + base commit, Multilingual | `SWE-bench/SWE-bench_Multilingual` (test) | `846e647` | `data/sources/multilingual.parquet` |
| Issue text + base commit, Pro | `ScaleAI/SWE-bench_Pro`, config `v1` (test) | `2d52cb3` | `data/sources/pro_v1.parquet` |

The benchmark file has 848 rows: `instance_id`, `ground_truth` (core regions, optional regions
per model, main files), `dataset` (`verified` 451 / `pro` 215 / `multilingual` 182). It has **no
issue text and no base commit**; `prepare_data.py` joins them in from the three source benchmarks
(all 848 ids match; Pro ids carry an `instance_` prefix there, and only the `v1` config holds all
215). The result is `data/instances.jsonl`.

## Official protocol, as read from the paper and the code

- **Output**: a ranked list of `(path, start, end)`, repository-relative, 1-based inclusive.
- **K = 5**: "each explorer is asked to return its five most relevant regions" (section 4.1);
  the official runner scores `preds[:5]`.
- **Line budget B = 500** (also 100 and 300 in the evaluator): it is not a cap on the submission.
  It is where the rank-aware metrics stop reading the ranked list (`nDCG@500`, `Recall@500`).
  An explorer may return more than 500 lines; the lines past the budget just stop counting there.
- **Scoring target**: `read_core_regions` only. Optional regions count for context efficiency and
  the noise rates.
- **Metrics** (per instance, then averaged; an empty prediction scores zero). The paper's main
  table columns, with the official metric name:

  | Column | Official name | Definition |
  | --- | --- | --- |
  | HitReg | `hit_region_rate` | core regions overlapped by at least one predicted region / core regions |
  | Prec | `precision` | predicted lines that are core lines / predicted lines |
  | Rec | `recall` | predicted lines that are core lines / core lines |
  | F1 | `f1_score` | harmonic mean of the two |
  | HitFile | `hit_file_rate` | core files that appear in the prediction / core files |
  | nDCG@500 | `ndcg_at_500` | DCG of per-region core-line gain over the prefix within 500 lines, over the ideal |
  | Rec@500 | `recall_at_500` | recall of the first 500 predicted lines |
  | FUH | `first_useful_hit` | `1 - i/|P|`, `i` the 0-based rank of the first region touching a core line |
  | CtxEff | `context_efficiency` | predicted lines inside core or optional regions / predicted lines |
  | NoiseReg (lower is better) | `noise_region_rate` | predicted regions overlapping neither core nor optional / predicted regions |

  The paper calls Precision, nDCG@500, HitFile and CtxEff the primary ones. The evaluator also
  returns `noise_file_rate`, `weighted_core_coverage`, `optional_coverage`, `ndcg_at_100/300`,
  `recall_at_100/300`; all 17 are in the summary JSON.

**Scoring uses the official code.** `score_explore.py` loads `ExploreEvaluator` from
`third_party/official-code/eval.py` and calls its `evaluate_<metric>` methods; the metric list is
read out of the official `eval_runner.py`. No metric is reimplemented.

## Layout

```
prepare_data.py          join benchmark + source benchmarks -> data/instances.jsonl, data/repo_sizes.json
make_subset.py           subset.json (60) and smoke.json (5), seeded
fetch_subset_repos.py    repos/<instance_id>/ at the base commit
run_explore.py           the agent loop
score_explore.py         official scoring + per-model summary
mock_openai_server.py    scripted OpenAI-compatible server for testing
test_harness.py          offline checks (tools, sandbox, parsing, context trimming)
explore_common.py        shared helpers
subset.json  smoke.json  the instance lists
data/                    downloaded benchmark data          (third party)
third_party/             official code                      (third party)
paper/                   the paper                          (third party)
repos/                   repository checkouts               (third party)
runs/                    outputs
```

The scripts are stdlib-only Python (3.10+). `prepare_data.py` alone needs `pyarrow`, which is in
`.venv` (`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pyarrow`).

## Commands

Everything below is run from this directory. Steps 1-3 are already done; they are listed so the
state can be rebuilt.

```bash
# 1. data (already downloaded; the URLs and revisions are in the table above)
.venv/bin/python prepare_data.py                     # -> data/instances.jsonl, data/repo_sizes.json

# 2. subset (deterministic; rerunning reproduces the same files)
.venv/bin/python make_subset.py                      # -> subset.json, smoke.json   (--seed 1234)

# 3. checkouts
.venv/bin/python fetch_subset_repos.py --instances subset.json

# 4. run one model (server already listening on --base-url)
.venv/bin/python run_explore.py \
    --base-url http://127.0.0.1:8765/v1 --model MODEL_NAME \
    --instances subset.json --out runs/MODEL_NAME
#    interrupted or errors? the same command plus --resume continues (errored instances are retried)

# 5. score
.venv/bin/python score_explore.py \
    --predictions runs/MODEL_NAME/predictions.jsonl --instances subset.json
#    -> prints the tables, writes runs/MODEL_NAME/summary.json and scores.jsonl
```

Quick check before a long run: `--instances smoke.json --out runs/MODEL_NAME-smoke`.

Useful `run_explore.py` options (all in `--help`):

| Option | Default | |
| --- | --- | --- |
| `--max-turns` | 30 | model responses before the forced submit turn |
| `--max-tokens-per-turn` | 2048 | `max_tokens` of each request |
| `--ctx-budget-tokens` | 28000 | prompt + completion per request; the conversation is trimmed to fit |
| `--request-timeout` | 1800 | seconds per request |
| `--retries` / `--retry-backoff` | 3 / 5 s | network errors, timeouts, HTTP 5xx/429; delays 5, 15, 45 s |
| `--max-wall-s` | 0 (off) | per instance; past it, exploration stops and the forced submit turn runs |
| `--tool-mode` | `native` | `text` describes the tools in the prompt, for a server without tool calling |
| `--extra-body` | `{}` | JSON merged into every request (server-specific switches, e.g. thinking) |
| `--tool-output-chars` / `--read-max-lines` | 6000 / 150 | caps on every tool result |
| `--rg-path` | `rg` on `PATH` | `none` forces the Python fallback |
| `--max-consecutive-errors` | 5 | stops the run when the server is evidently down |
| `--resume` | off | without it an existing `predictions.jsonl` is refused, never overwritten |

### Test without a model

```bash
.venv/bin/python test_harness.py                              # offline unit checks
.venv/bin/python mock_openai_server.py --port 8799 &
.venv/bin/python run_explore.py --base-url http://127.0.0.1:8799/v1 --model mock \
    --instances smoke.json --out runs/mock-smoke --max-turns 9 --request-timeout 2 --retry-backoff 0.3
.venv/bin/python score_explore.py --predictions runs/mock-smoke/predictions.jsonl --instances smoke.json
.venv/bin/python score_explore.py --oracle --instances subset.json    # ground truth as prediction -> runs/oracle/
.venv/bin/python test_harness.py /path/to/rg                  # also checks the ripgrep backend
```

The mock plays five scripts over the five smoke instances: native tool calls; JSON blocks in
plain text; never submitting (forced final turn); an HTTP 500, a timeout, a sandbox escape, broken
JSON arguments, an unknown tool, two calls in one turn, an invalid submission; and the official
`RELEVANT_FILES:` text format. Its regions are arbitrary files, so its scores are zero by design;
`--oracle` is the check that scoring is wired correctly (precision 1.0).

## The agent loop

- Tools (standard OpenAI `tools` / `tool_calls`): `grep` (ripgrep regex, optional glob/path,
  60 matching lines), `find_files` (glob), `list_dir`, `read_file` (line range, 150 lines per
  call), `submit` (ranked regions; ends the episode).
- Read-only and sandboxed: there is no tool that writes or runs a command. Every path is resolved
  (symlinks included) and refused unless it stays inside `repos/<instance_id>/`. ripgrep gets its
  arguments as a list with the pattern after `-e` and the path after `--`, does not follow
  symlinks, and ignores the user's config.
- Every tool result is cut to 6000 characters. `read_file` stops at a whole line and says where to
  continue.
- Plain-text answers are understood too: `<tool_call>{...}</tool_call>`, a JSON object
  `{"name", "arguments"}` (fenced or not), a bare `{"regions": [...]}`, and the official
  `RELEVANT_FILES:` list of `path:start-end` lines. A reply with no tool call gets one reminder;
  three such replies in a row end the exploration.
- When the turns run out, one extra request offers only `submit` with `tool_choice` forcing it
  (falling back to `required`, then `auto`, if the server refuses). That prediction has status
  `forced_submit`. Nothing usable: status `no_submission`, empty prediction, scored as zero.
- Context: before every request the conversation is estimated (characters per token, recalibrated
  from the server's `usage.prompt_tokens`) and trimmed to `ctx-budget - max-tokens-per-turn`:
  first the oldest tool outputs become one-line stubs (the calls stay visible), then the oldest
  whole turns are dropped (the issue message gets a note listing the files they had read), and
  only then is anything cut mid-text. The system prompt and the issue are always kept. If the
  server still reports a context overflow, the budget shrinks by 20% and the request is repeated.
- Inline `<think>` blocks and `reasoning_content` are saved in the transcript and not sent back.

Outputs in `--out`:

- `predictions.jsonl`: one row per instance, appended and fsynced as each finishes: `regions`
  (scored), `raw_regions` (as submitted), `dropped_regions`, `status`, `stop_reason`, `turns`,
  `wall_time_s`, `usage` (summed token counts), `timings` (summed server `timings` counters),
  counters for tool calls, tool errors, text-fallback turns, elided outputs, dropped turns.
- `transcripts/<instance_id>.json`: every message (untrimmed), and per request the latency, the
  `usage` and `timings` objects exactly as returned, the finish reason and what trimming was applied.
- `run_config.json`: the arguments of each invocation.

## The subset

`subset.json`: **60 instances, 48 repositories, seed 1234**.

| Source benchmark | n | | Language | n |
| --- | --- | --- | --- | --- |
| SWE-bench Multilingual | 30 | | python | 18 |
| SWE-bench-Pro | 16 | | go | 7 |
| SWE-bench Verified | 14 | | js | 7 |
| | | | c, cpp, java, php, ruby, rust, ts | 4 each |

Strata are (source benchmark, language) with fixed quotas (`QUOTAS` in `make_subset.py`):
verified/python 14; pro: python 4, go 5, js 5, ts 2; multilingual: c, cpp, java, php, ruby, rust
4 each, go, js, ts 2 each. Why this shape:

- The full benchmark is 53% Verified (all Python) and 25% Django alone. A proportional 60 would be
  about 32 Python-Verified instances and 1-2 per other language, which makes a per-language table
  meaningless. The quotas give every one of the 10 languages at least 4 instances and each source
  benchmark at least 14. **The subset's overall mean is therefore not comparable to the paper's
  848-instance mean**; it weights non-Python languages far more.
- Inside a stratum, repositories are ordered by GitHub-reported size and drawn round-robin,
  smallest first, one instance per repository per round, so no repository dominates and small
  ones are preferred. Repositories over 1 GB are a last resort and none was needed: this leaves
  out `gravitational/teleport`, `protonmail/webclients`, `mrdoob/three.js`, `facebook/docusaurus`.
- Which instance of a repository is drawn is a seeded shuffle (one generator per stratum).

`smoke.json`: 5 instances of the subset from its smallest repositories, one per source benchmark
first, then new languages: flask (python, verified), fpm (ruby), ripgrep (rust), jq (c)
(multilingual), vuls (go, pro).

Checkouts: `repos/<instance_id>/`, one shallow fetch of exactly the base commit, HEAD verified,
`.git` removed. Measured: **60/60 checked out, 1.0 GB** for `repos/` (largest: matplotlib 78 MB, django 52 MB),
1.2 GB for this whole directory including `.venv`. Per-instance sizes are in `repos/_manifest.json`.

## Deviations from the official protocol

1. **A subset, stratified, not the 848 instances** (above). Numbers are comparable between models
   run through this harness, not with the paper's tables.
2. **The scaffold is this harness, not one of the paper's.** The paper's agentic explorers are
   Claude Code, Codex, OpenHands, Mini-SWE-Agent (bash, 25 steps), AweAgent and four localizers.
   Here the model has four fixed read-only tools, 30 turns, capped tool output and a 28k-token
   conversation that is trimmed. The prompt wording follows the official explorer prompts (root
   cause, no edits, at most 5 regions ordered by relevance) and, like them, does not mention the
   500-line budget.
3. **Issue text is the source benchmark's `problem_statement`.** The benchmark file ships none and
   the official runner reads it from trajectory files that are not released. For SWE-bench-Pro
   only `problem_statement` is given, not the `requirements` and `interface` fields that Pro's own
   agents also receive; whether the paper's explorers saw those is not stated.
4. **Language labels** for Multilingual instances come from a table in `prepare_data.py` (the
   dataset has no language column; JavaScript and TypeScript are split by repository). Pro's come
   from its `repo_language`; Verified is Python.
5. **Prediction clean-up before scoring** follows the paper's appendix C, which the official
   runner does not implement: after taking the first 5 regions (official order of operations),
   regions whose path is not a file in the checkout are discarded and intervals are clipped to the
   file. The official runner scores regions as given, so there a region `file.py:1-100000` counts
   100000 predicted lines. `score_explore.py --no-validate` gives the official-runner behaviour.
   When a submission has no valid region at all and turns remain, `submit` returns an error and
   the model may submit again (at most twice).
6. **Missing predictions score zero** and stay in the mean (appendix C: empty predictions receive
   zero). The summary reports how many instances had no or an empty prediction.
7. **Snapshots are git checkouts** of the base commit; the official helper downloads GitHub
   archives, which can omit `export-ignore`d files.
8. `grep` uses ripgrep when `rg` is on `PATH`, else a Python `re` fallback with the same output
   shape (slower, and Python regex syntax instead of Rust's). Use the same backend for every model.
   **This Mac has no standalone `rg` binary** (the `rg` in the interactive shell is a shell function
   around another program, which a subprocess cannot see), so as things stand the fallback is what
   runs: `brew install ripgrep` before the real runs. `run_explore.py` prints the backend it uses
   on its first line.

## Things to know about the official evaluator

These are properties of the official code, kept as they are, not choices of this harness.

- **nDCG in the released code is not the paper's appendix C.** The paper describes gain as newly
  covered core lines and an ideal built greedily from ground-truth regions under the budget. The
  code (`eval.py::_ndcg_at_line_budget`) uses each predicted region's core-line count, weights
  lines in `main_files` by 1.5, does not deduplicate overlapping regions, and takes as ideal the
  *same predicted regions* re-sorted by gain density. So it measures how well the submitted
  regions are ordered, not how much was found, and the first region always counts even when it
  alone exceeds the budget. An oracle prediction can score low on it (jq-2658 in the smoke set:
  0.005, because a 5-line region precedes a 728-line one).
- **Ground-truth regions sometimes run past the end of the file** at the base commit (for example
  `lib/fpm/package/empty.rb` 1-220 in fpm-1850, a 13-line file). Those lines cannot be predicted
  after clipping, so recall has a ceiling below 1 on such instances. In the subset this is 1.3% of
  the core lines (1158 of 89265), touching 14 of the 60 instances; three of those regions (all in
  `tutao__tutanota-befce4b...`) name `build/prebuilt/*.d.ts` files, build output that no source
  checkout contains.
- **K=5 caps the oracle too.** Instances with more than five core regions (most SWE-bench-Pro ones:
  up to 15) cannot be fully covered by five regions. Scoring the ground truth itself on the subset
  (`score_explore.py --oracle --instances subset.json`) gives HitReg 0.909, Prec 1.000, Rec 0.868,
  HitFile 0.916, nDCG@500 0.881, Rec@500 0.561, FUH 1.000; the paper's Oracle row on all 848 is
  0.915 / 1.000 / 0.953 / 0.923 / 0.858 / 0.576 / 1.000. Read a model's numbers against that
  ceiling, not against 1.0.
- The released file has 64 distinct repositories by source-benchmark `repo`, not the 203 the paper
  states; the instance count (848) and the three sources match.
- A region with `end = -1` means "to the end of the file" in the evaluator; this harness always
  writes explicit line numbers.
