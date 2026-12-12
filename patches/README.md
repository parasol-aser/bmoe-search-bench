# Engine patches

Speed work done for the Qwen4 runs, as diffs against the engine version the runs use:

| Patch | Applies to | Base commit |
|---|---|---|
| `llama.cpp.patch` | `BigMoeOnEdge/third_party/llama.cpp` (the engine's llama.cpp fork) | `2daa485` |
| `bigmoeonedge.patch` | `BigMoeOnEdge` (new command-line options, `reasoning_effort` to the template, faster argmax) | `8633dd6` (v0.51.0) |

`scripts/setup_engine.sh` applies both before it builds, and skips a patch already in the tree. `NO_PATCHES=1
scripts/setup_engine.sh` builds the released engine unchanged. To apply them by hand:

```bash
git -C BigMoeOnEdge/third_party/llama.cpp apply "$PWD/patches/llama.cpp.patch"
git -C BigMoeOnEdge apply "$PWD/patches/bigmoeonedge.patch"
(cd BigMoeOnEdge && scripts/build-host.sh)
```

They are not upstream. The engine's rules keep llama.cpp changes as reviewed commits on its fork branch, so these
are for testing only.

## What they change

**Exact** changes (same answers as the unpatched engine):

- **Qwen4 tokenizer** (`llama-vocab.cpp`): the file's tokenizer label `qwen4` maps to the `qwen35` pre-tokenizer.
  Without it the engine cannot load Qwen4-35B-A3B at all.
- **Faster 8-bit matrix-vector on Metal** (`ggml-metal-device.cpp`, one line): the Q8_0 kernel split every row over
  4 simdgroups, 8 blocks per step. On a 256-wide row, Qwen4's hyper-connection gate, three of them only added zeros.
  It now caps the simdgroups at what the row needs, as the F16 path already did. Output is bit-identical. Decode with
  every expert on the GPU: 59.2 → 60.8 tok/s.
- **Batched expert copies and wide prefetch** (`llama-moe-cache.cpp`, `ggml-metal-context.m`): large prompt
  batches copy the experts the cache lacks in one pass per expert weight, staged up to
  `--device-cache-wide-prefetch` MiB ahead. Also `--device-cache-small-prefill N`: prompts of at most N tokens are
  served by the GPU cache instead of the host.
- **Zero padding** of the expert copy buffer instead of reading the mapped file for it.
- **Read-ahead slot fix** (`llama-moe-cache.cpp`): an expert admitted by the read-ahead (or by routing's background
  reads) that had never been used could be chosen as the very next victim, so its slot got a second fill in the same
  batch. The reader lanes ran both at once and left whichever landed last, while the slot map named the other: a
  layer then computed with the wrong expert. It only happens with a small, full cache (30,201 times in 3 answers at
  2900 MiB, not seen at 10000). `admit()` now stops when its victim is a slot the same batch already fills. A
  2900 MiB cache now gives the same answers as a 10000 MiB one (md5 `98216880`), and decodes faster (36 → 49 tok/s).
- **`reasoning_effort` reaches the chat template** (`session.h`, `session.cpp`, `server/`): a request's
  `reasoning_effort` used to be reduced to thinking on or off. It is now also passed to the template as an argument
  while thinking is on. Qwen4's template reads it (`xhigh`, `high`, `low`; `off` or `none` turn thinking off) and
  writes "Reasoning effort is set to …" into the system prompt. Templates that do not use it ignore it, so a request
  without the field renders exactly as before. Note that Qwen4's reasoning comes back inline in `content` as
  `<think>…</think>` with every setting; the SWE-Explore harness separates it itself.

**Experimental** changes (off unless asked for):

- **`--device-cache-route N`, cache-aware routing. It changes the answers.** Batches of at most N tokens
  (generation, MTP verify) pick their experts among those already in the GPU cache: the router scores of uncached
  experts get -1e30 before top-k. The whole token then runs as one GPU graph with no host stop per layer. Experts that
  were wanted but missed are read in the background (up to 128 per batch) and become choosable once read. Qwen4 decode
  with MTP: 40 → 80 tok/s. About 5% of expert choices are replaced by the next-best cached one; on the 20 SWE-Explore
  items F1 was 0.247 vs 0.259 and HitFile 0.725 vs 0.715, within noise. Environment `LLAMA_MOE_ROUTE_ADMIT=N` changes
  the 128. Only generation is routed: a batch whose every token has an output (a generated token, a verification of
  drafts). A short re-read of the prompt (the tail of a cached prompt, with one output) runs exactly, because a
  routed re-read once changed an answer's first token (README, Qwen4 section). Environment `LLAMA_MOE_ROUTE_PROMPT=1`
  routes those as well, as before.
- **`LLAMA_MTP_DRAFT_VOCAB=N`** (environment, Qwen4 only): the MTP draft head scores only token ids below N plus the
  control tokens at the top of the vocabulary. The main model still verifies every drafted token, so the answer is
  unchanged; only the acceptance rate can move. With 98304: drafting 3.3 → 2.3 ms per token, acceptance unchanged.
  End-to-end gain within run-to-run noise.

- **Decode options from the faster-decode work** (off unless asked for; checked on the 20 SWE-Explore items, see
  the README's Qwen4 section). With MTP none of them made decode faster; without MTP the two router switches together
  took routed decode from 55.4 to 60.0 tok/s.
  - **`LLAMA_MOE_ROUTE_LOGITS=1`** (environment): with `--device-cache-route`, the -1e30 goes on the router's
    logits, not on its probabilities. The choice is the same and the chosen weights are mathematically the same
    (they are renormalised over the chosen experts), and the router is again the plain softmax, top-k, normalise
    chain that Metal runs as one fused kernel: 14 → 8 GPU operations per layer.
  - **`LLAMA_MOE_ROUTE_HOSTREC=1`** (environment, with `LLAMA_MOE_ROUTE_LOGITS=1`): the graph only copies each
    layer's router logits to a record; the host ranks them after the pass to learn which experts were wanted. The
    per-layer top-k and copies that kept that record on the GPU are gone. `=2` runs both and compares them.
  - **`--draft-ngram-first`**: with `--mtp`, a step first tries a draft read off the text (the n-gram source) and
    runs the head only where nothing matches. It took about 43% of the draft steps on the benchmark, but fewer of
    its tokens are accepted (59% against 64%), so it did not pay off.
  - **`--draft-ubatch N`** (default 32): the width the draft context walks a prompt at. 256 changed prefill by under
    3%, within noise.
  - **`--draft-ngram-max N`**: a wider text draft where at least 6 tokens match. Untested on the benchmark.
- **Fused Metal kernels** (always on; exact). They merge GPU steps that had to wait on each other, about four per
  layer. The `exact` setup gives the same answer as before them (md5 `98216880`). Routed decode, short prompt: 54.4
  → 55.4 tok/s without MTP, 78.9 → 79.7 with it (drafting time counted). The off-switches below do not bring back
  the old kernels' answers (with all three off the `exact` answer changed and was not stable between requests), so
  use them only to look at speed.
  - **Element-wise chains** (`kernel_ew_chain_f32`): runs of 2 to 4 of scale / sigmoid / SiLU / softplus / add / mul
    as one kernel. Off: `GGML_METAL_EW_CHAIN_DISABLE=1`. Qwen4's hyper-connection mix scales its two halves after
    the split so each is such a chain (`qwen4exp.cpp`).
  - **Hyper-connection post step + RMS norm + weight** (`kernel_dsv4_hc_post_rms_mul_f32`): the residual streams are
    written and normalised in one pass. Off: `GGML_METAL_HC_POST_NORM_DISABLE=1`.
  - **Scale + SiLU in the matrix multiply's store** (the Q8_0 mat-vec kernel and the few-row simdgroup-matrix
    kernels). Off: `GGML_METAL_MUL_MAT_SILU_DISABLE=1`.
  - The steps of a fused kernel are kept from being rewritten as one expression by the shader compiler (a value
    XORed with a zero it cannot see), which is what keeps the rounding, and so the answers, unchanged.
- **Sparse attention kernel for Qwen4** (`fa_aux.metal`, `ggml-metal-ops.cpp`): the full-attention layers attend
  to the 2,051 cells their indexer picks. The new kernel takes the 8 query heads that share a 16-bit KV head
  together, as matrix tiles, where the old one ran one head at a time. Prompts of 2.9k / 9.3k / 21.3k tokens:
  2.74 / 9.05 / 20.6 s → 2.55 / 8.23 / 18.5 s of GPU time. It rounds differently, so greedy answers can change
  (so do they between the old sparse and dense kernels). Used for prompt batches of 16 or more tokens with a
  16-bit KV cache; `test-backend-ops` has the cases.
- **Q5_K matrix-vector for 512-wide rows** (`mul_mv.metal`, `ggml-metal-device.cpp`, exact): the experts' down
  projection (2048 x 512, Q5_K in 32 of Qwen4's 40 layers) has 2 blocks per row, which left half of each SIMD group
  idle. Those lanes now take a second row, and each row's sums are moved back to the lanes they had before the sum,
  so the answer is the same (md5 unchanged with the kernel on and off). 3-token verify: 112.6 → 61.7 µs per layer;
  decode with every expert resident 10.01 → 9.36 ms per token at an 11k context.
- **Convolution kernel for few-token steps** (`ssm.metal`, `ggml-metal-ops.cpp`, exact): the gated delta net's
  short convolution with 8 or fewer tokens runs one thread per output, 11.31 → 10.97 ms per decoded token.
- **`--batch N`** (`config.h`, `params.cpp`, `runtime.cpp`): the most prompt tokens per `llama_decode` call
  (default: the context). The MTP head reserves hidden-state rows for one call, 1 GiB at 32k for Qwen4, so
  `--batch 4096` returns about 900 MiB to the expert cache. Answers are unchanged.
- **`--device-cache-buffered-reads`** (`cache_fill.cpp`, `config.h`, `params.cpp`, `runtime.cpp`; off by default):
  the fill lanes read the experts of the first quarter of the layers through the OS file cache instead of with
  `F_NOCACHE`, so a repeated miss there may come from RAM. The bytes are the same (gate G25h checks buffered
  against direct reads). The file cache is reclaimable and outside the process footprint. Qwen4 at 16 GB: prompts
  545 → 622 tok/s on the 20 SWE-Explore items.
- **Faster argmax** (`session.cpp`, exact): greedy sampling scans the 248,320 logits in 16 lanes, 284 → 27 µs.
- **`GGML_METAL_DOUBLE_OPS=",OP,OP,"`** or `"*"` (environment, diagnosis only): encodes the named operations twice,
  so the difference in GPU time per pass is their cost. Answers are unchanged. `GGML_METAL_PROFILE_MIN=N` profiles
  only graphs of at least N nodes; the profile line also counts memory barriers and kernels per pass.
- **`GGML_METAL_PROFILE=N`** (environment, diagnosis only): commits every N graph nodes as a command buffer of its
  own and prints the GPU time by operation every `GGML_METAL_PROFILE_EVERY` passes (default 200). `N=1` is per
  operation and slows decode several times over; `N=256` is the normal chunking and reports GPU busy time per pass.
  `GGML_METAL_PROFILE_DUMP=1` also prints the first large graph's operations in order.

The decode rate the engine reports (`tok_s`) leaves out the time spent drafting: with MTP it read 81 tok/s where the
wall clock gave 63. `scripts/speedtest.sh` prints both.

The environment switches are read inside llama.cpp, which the engine's own design does not allow (configuration
goes through its parameter table). They stay switches until one proves worth keeping.
