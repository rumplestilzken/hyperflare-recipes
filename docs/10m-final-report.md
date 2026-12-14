# Hyperflare 10M lane — engine and change report

**Date:** 2026-12-13  
**Branch:** `build10M` (recipes); engine checkout `build10M`  
**Status:** cold single-shot reach and needle verified; full three-gate acceptance not yet run.

This report describes the engine that produced the 10M run, the exact changes
made around it, and the work that remains. It deliberately separates what the
run proved from what it did not.

---

## 1. Result in one table

| Field | Result |
| --- | --- |
| Request | one `/v1/chat/completions`, streamed, temperature 0, `max_tokens=768` |
| Prompt tokens | **10,350,539** |
| Cached tokens | **0** |
| Completion tokens | **610** |
| TTFT | **10,690.23 s** — 2 h 58 m 10 s |
| Wall | **10,705.08 s** — 2 h 58 m 25 s |
| Decode | **14.85 s**, **41.0 tok/s** |
| Needle | line **184,819** of 369,640 — 50.0% |
| Passkey | **`ZQ7-L952EU`** — HIT |
| Peak spark1 | **91 °C** ACPI / 73 °C GPU |
| Peak spark2/3/4 | 87 / 85 / 82 °C |
| Minimum spark1 MemAvailable | **23,229 MiB** |
| Clocks | **1600 MHz**, locked on all four |
| Guard | no trip; 43,200 s time guard unused |

The final answer was:

> `ZQ7-L952EU`  
> It appeared as a standalone “IMPORTANT RECORD” line immediately after Record
> 184819. It sat directly before Record 184820, interrupting the numbered
> record sequence.

The important cold-start fact is `cached_tokens: 0`: the request did not use the
lane's warm-up, a prefix-cache self-test, or any staged prefix. The first request
after `/health` was the 10M request itself.

---

## 2. What the engine is

Hyperflare is a two-phase local inference system:

1. **Ignition**, in Python, prepares a model.
2. **Helios**, in Rust, serves the prepared artifact.

That split is the central design decision: Python gets the model ecosystem,
compilers, and kernel-tuning tools; the serving process gets Rust ownership,
sockets, scheduling, and graph replay without a Python interpreter.

### 2.1 Ignition: preparation

Ignition loads the checkpoint, composes the model, chooses the execution
layouts, tunes kernels, plans memory, compiles forwards, and captures CUDA
graphs. It uses PyTorch, Transformers, FlashInfer, and b12x directly. The model
recipe owns the model-specific dataflow; core Ignition owns the shared
preparation machinery.

The output is a **runtime core**: a signed `.safetensors` bundle plus cache
companions containing:

- model and rank weights;
- tuned kernels and execution resources;
- captured graph records;
- page and state layouts;
- tokenizer, chat-template, sampling, and image-frontend assets;
- a manifest and locations table.

The packed 10M core is `506,220,906,144` bytes — about 471.5 GiB — at
`spark1:/home/nick/flare-runtime/dsv41f-ablit-tp4-10m-b2048`.

### 2.2 Helios: serving

Helios loads the core into `NativeModel`, starts one execution thread per rank,
binds the HTTP listener, and serves entirely from captured graphs. Rust owns:

- HTTP/SSE and the native tokenizer/chat-template;
- admission, scheduling, page reservation, eviction, preemption, and
  readmission;
- KV/page ownership, prefix checkpoints, and continuation state;
- graph submission, completion validation, sampling state, and output parsing.

The runtime contract forbids allocation, compilation, or graph capture in
steady state. A request that does not fit a prepared capacity fails admission
rather than silently shrinking a chunk or compiling a new shape.

### 2.3 Graph families and scheduling

The served graph families are:

- **Prefill** — metadata, embedding, model forward, cache writes, state updates,
  optional final-token sampling.
- **Decode** — pending token, forward, sample, penalty/RNG state, completion
  record.
- **Resume sampling** — sample from a saved final hidden vector.
- **Vision** — image patch encoding into fixed feature storage.
- **State maintenance** — initialize, restore, or snapshot a continuation row.

For this lane the prefill chunk is **2,048 tokens**, the maximum concurrency is
**1**, and the graph budget is **18**. The scheduler admits one request with a
prompt reservation plus one output page, then grows the reservation a page
ahead of decode. A single 10M request therefore owns essentially the whole KV
pool; there is no room for a second concurrent 10M sequence.

### 2.4 DeepSeek V4.1 Flash geometry

The DeepSeek recipe uses compressed latent MLA attention with a packed latent
KV representation, sliding windows, Engram tables, and DSpark proposal
composition. The lane's prepared page geometry is:

- **890 bytes per token per rank**;
- **128 tokens per page**;
- **81,920 pages** for 10,485,760 tokens;
- about **8.69 GiB** of KV pages per rank for one full context.

The server reported `flare_total_kv_pages 81,920`; after the 10M request it
reported 938 free pages, which is the expected page use plus output. The lane
sets `KV_CACHE_LIMIT=context`, `KV_PAGES=96000`, `MEMORY_LIMIT=-16g`,
`MTP_DRAFT_TOKENS=7`, and `EMBEDDING_TABLE_CACHE=1G`.

The 10M checkpoint is not a new set of weights. It is the abliterated 1017
snapshot with only `config.json` changed:

```json
"text_config": {
  "max_position_embeddings": 10485760,
  "rope_scaling": {
    "rope_type": "yarn",
    "factor": 160,
    "beta_fast": 32,
    "beta_slow": 1,
    "original_max_position_embeddings": 65536
  }
}
```

The original model has a 65,536-token window and factor 16. The pack uses
factor 160, so 160 × 65,536 = **10,485,760**. The shards, index, tokenizer, and
other assets are byte-identical; the pack directory is a hardlink clone.

### 2.5 TP4 across four Sparks

Each Spark runs one rank and one GPU. Rank zero also serves the HTTP API on
port 8000; the four ranks connect over CX7 RoCE through RoCEnante collectives.
The serving group is launched by Orbit:

- **controller** on `orch` (10.0.0.222), running `flare orbit`;
- **agent** on each Spark, listening on port 29900;
- **rank processes** launched by the agents;
- rendezvous at `10.0.0.133:29800`;
- rank zero sends the signed core and peers verify it before loading.

For this lane the working fabric is **one rail**: `ROCE_HCA=rocep1s0f1`,
`HIDE_FABRIC_B_DEV=1`, and the host's fabric-B interface masked only inside the
agent's sysfs view. Two rails had poisoned the collective at sequence 1, so the
working configuration deliberately presents one active CX7 device. The lane does
not rewrite host networking.

### 2.6 Request path for the 10M run

1. `hf-lane up` started the four agents and ranks from the prepared 10M core.
   Rank zero became healthy after **753 s**.
2. The client generated a 369,640-line document, 44,535,860 characters, with
   the needle at line 184,819.
3. It sent one streamed chat request to `10.0.0.133:8000`.
4. Helios tokenized the prompt to **10,350,539 tokens**, reserved the page
   range, and prefilled in 2,048-token chunks.
5. The first output token arrived after **10,690.23 s**. The prefill average was
   **968 tok/s**; long-context attention, not the short-context 3.5–4.2k tok/s
   figure, set the wall time.
6. Decode produced 610 tokens in **14.85 s** at **41.0 tok/s**.
7. The server retained the prefix pages; the lane remained healthy.

---

## 3. What changed from the original engine

### 3.1 Engine repository: unchanged

`hyperflare-inference-ref` is at `206ba5f0` on `build10M`, and that commit is
identical to `origin/main`. There is no local engine diff, no engine commit, and
no special engine binary change in this work. The context ceiling and the
checkpoint metadata hook are recipe-side.

That is worth stating plainly because the project's serving behavior changed
substantially without an engine fork: the 10M core is a larger prepared
artifact, not a patched Helios model path.

### 3.2 Recipes repository: the actual changes

The `build10M` recipe branch contains nine changed files relative to `main`
(+1,595/−12 before this report and the runner). They fall into five groups.

| File | Change | Why |
| --- | --- | --- |
| `hyperflare_recipes/recipes/deepseek41/recipe.py` | add `_inspect_replacement` and pass it to `RECIPE` | Let an unregistered checkpoint directory declare its own `max_position_embeddings`; the 10M pack's `config.json` supplies 10,485,760 instead of the recipe's 1,048,576 default. |
| `hyperflare_recipes/recipes/deepseek41/bootstrap.py` | `MAX_CONTEXT = 10_485_760`; guard accepts up to it | The old validation rejected any context above 1,048,576 even though the page geometry fits the larger window. |
| `hyperflare_recipes/components/packed_speculation.py` | pad the validation reduction to `(capacity + 7) // 8 * 8` BF16 elements | At export concurrency 1 the tensor was `(2, 1)` BF16 — four bytes. b12x RoCE reductions require contiguous 16-byte BF16 packs. Padding to eight elements fixes the export without changing agreement, which still reads only live rows. |
| `docker/Dockerfile.serve` | `COPY . /ctx`; use `/ctx/flare-src` when present, else clone | `build10M` is not on the public upstream. The build must stage the local engine tree rather than clone a branch that does not exist there. |
| `bin/hf-lane` | `LANE_ENV`, engine staging, serve-image tag, staged controller context, `EXPORT_CONCURRENCY`, `EXPORT_MODEL`, `ALIAS` | Make the 10M profile selectable; make the image use the staged engine; make the prepare image inherit the matching `flare` binary; allow export planning concurrency to differ from serve concurrency; skip host-path model validation for a directory. |
| `conf/lane.10m.env` | new 10M profile; `KV_PAGES=96000`, `EXPORT_CONCURRENCY=1` | One full 10.49M context, one request at serve, enough host memory for forward compilers. |
| `tools/needle_staged/needle_ladder.py`, `needle_staged.py` | staged ladder and telemetry/guard harness | Graduated long-context tests with per-stage cooldowns and live thermal/memory cuts. |
| `tools/needle_staged/run_10m_single.py` | cold single-shot runner | The final proof: no warm-up, no self-test, no staged prefixes; one request. |
| `docs/10m-pack-spec.md`, `docs/10m-final-report.md` | plan, final result, and this report | Keep the design, evidence, and remaining work together. |

### 3.3 Configuration choices that are load-bearing

- **Export at concurrency 1, not 3.** The prepared contract must bake a full
  10,485,760-token guarantee. At c=3 the guaranteed token count is only
  7,877,760, and the larger page pool leaves too little host memory for the
  forward compilers.
- **Serve at concurrency 1.** One 10M turn fills the 81,920-page pool.
- **`KV_PAGES=96000`** is the preparation cap; the engine's actual 10M pool is
  81,920 pages.
- **`MEMORY_LIMIT=-16g`** leaves host memory for the engine and guard.
- **`MTP_DRAFT_TOKENS=7`** keeps the DeepSeek DSpark path available.
- **One rail.** The two-rail path broke collectives; the lane pins the working
  CX7 device rather than editing host networking.
- **1600 MHz for the final run.** The 1800 MHz attempt hit 92 °C at 2,134,016
  tokens and was cut. The successful full run at 1600 MHz peaked at 91 °C.

### 3.4 What was not changed

- No checkpoint shards, index, tokenizer, or tokenizer config were modified.
- No engine source, kernel, scheduler, or graph contract was modified.
- No SGLang component is in this lane. SGLang appears in the design only as
  evidence that decode context parallelism is a real lever; the flare pack is
  not an SGLang checkpoint and SGLang cannot serve this core.
- No DCP was added. DeepSeek `deepseek41` has no decode context parallel path;
  the 10M turn fits without it.

### 3.5 Build/version caveat

The prepare image's `ignition` CLI is still pinned by `uv.lock` to the upstream
`main@c513e46a`, while the serve image is built from the staged `build10M`
tree. The served core works, but the prepare and serve source revisions are not
the same commit. If a future 10M feature depends on a prepare-side `build10M`
change, install the staged tree over the lock explicitly rather than mixing the
two silently.

---

## 4. What the run proves and what it does not

### Proves

- A **cold single request** can consume a 10.35M-token prompt at TP4 on four
  Sparks with `cached_tokens=0`.
- The 10M-ish API path works: health, `/v1/models`, streaming chat completions,
  usage, and a final answer.
- The needle at 50% depth is retrievable.
- The lane can sustain the run without a node reset, heat-guard trip, OOM, or
  time-guard cut.
- At 1600 MHz, the four-node thermal envelope is sufficient for a 2 h 58 m
  prefill, with a 91 °C spark1 peak.

### Does not prove

- **Full §1 acceptance.** The spec's pass requires the needle, a 20-line table
  transcription, and a tool-call JSON. Only the needle was in this prompt.
- **Exact ceiling.** The prompt was 10,350,539, not 10,485,760; it left 135,221
  tokens of headroom for output and estimator error.
- **1800 MHz.** The 1800 attempt was cut at 92 °C at 2.13M tokens. The full run
  is a 1600 MHz result.
- **Multi-turn reuse, concurrency, reload, or a second 10M request.** The pool
  is sized for one turn; the retained prefix was not tested for a second turn.
- **DCP.** There is no DeepSeek DCP implementation in this branch.

---

## 5. What is next

1. **Decide the acceptance gate.** If needle-only is enough, freeze this as the
   10M reach result. If the spec's §1 remains the gate, add the 20-line table
   and tool-call JSON and rerun the single request.
2. **Decide the exact target policy.** For an exact test, use the served
   tokenizer to land within ±256 of `10,485,760 - output_budget`; do not cross
   the ceiling. The current 10,350,539 is a deliberate safety landing.
3. **Decide the clock.** 1600 MHz is proven at 91 °C peak. A 1700 or 1800 run
   needs a real thermal margin, not a short-run extrapolation. The 1800 attempt
   already failed at 2.13M tokens.
4. **Run the full three-gate prompt** if required: needle, exact transcription,
   and one parseable tool-call object, in the same request.
5. **Qualify a second turn / prefix reuse** if the project needs conversation
   behavior rather than one-shot reach.
6. **DCP2/4 only if prefill speed and heat matter enough.** It would halve or
   quarter the per-rank KV pages and attention work, but it is 3–6 weeks of
   engine work for DeepSeek and is not required for reach.
7. **Operational cleanup.** Preserve the core, results, and logs; then decide
   whether to leave the lane up, tear it down, drop page caches, and reset the
   clocks.

---

## 6. Evidence

- Results: `/home/nick/dev-data/hermes/hyperflare-bench/needle-10m-single-20261213-173700/results.json`
- Client log: `/home/nick/flare-runtime/lane-10m/single10m3.log`
- Lane log: `/home/nick/flare-runtime/lane-10m/up10m4.log`
- Core: `/home/nick/flare-runtime/dsv41f-ablit-tp4-10m-b2048`
- Pack spec: `docs/10m-pack-spec.md`
- Recipe branch: `build10M`; engine: `206ba5f0` (same as `origin/main`)
