# The 10M pack — one 10,485,760-token turn on abliterated 1017

**v1.0 — 2026-12-13 3:35 PM EST.** The pack, core, and cold single-shot lane are
built and served; the needle gate passed at 10,350,539 prompt tokens. This was
not the full three-gate acceptance in §1 — see “Final status” at the end.

**Locked 12-11:** core lives on spark1 in `/home/nick/flare-runtime/`; prior
cores are deleted; both run modes are in scope (single shot and staged with
cooldowns); pack name `deepseek-v4.1-flash-abliterated-10m`; SGLang is not a
path for this lane.

Scope: one turn at the DeepSeek V4.1 YaRN ceiling on the four-Spark Hyperflare
lane, TP4, abliterated 1017, built on the docker architecture (`bin/hf-lane`,
`docker/Dockerfile.serve`, `docker/Dockerfile.prepare`, per-node agents, Orbit
controller on orch), using the `build10M` trees:

- recipes: `7f73082` (`build10M`, local = gitea)
- inference: `206ba5f0` (`build10M`, local = gitea = origin/main)

## 0. The fork in one table

| Path | What it is | 10.49M reach | Cost / risk | State |
| --- | --- | --- | --- | --- |
| **A. Flare, no DCP** | The recipe as it exists: 890 B/token MLA pages, declared 10.49M, export at concurrency 3, one request at serve | **Fits** — 8.69 GiB pages against ~31 GiB of heap | One-line context guard + pack plumbing; thermal is the real risk | Ready to spec/build |
| **B. Flare + DCP2/4** | Port GLM-53/Kimi-style decode context parallelism into the `deepseek41` recipe | Fits with 4.34 GiB (DCP2) / 2.17 GiB (DCP4) of pages; also cuts per-rank attention work | **Not a knob.** ~800 lines of reference DCP machinery plus integration; 3–6 weeks engine work + qualification | Does not exist for DeepSeek |
| ~~C. SGLang~~ | SGLang cannot serve a flare pack; it appeared only as the one implementation where DCP exists | — | Not this lane | Out |

**Recommendation:** A is the only renderable 10M turn today, and it does not
need DCP to reach 10.49M — the page arithmetic already clears with ~31 GiB of
slack. B is the right lever for prefill *speed and heat*, not for reach; if DCP
is a hard requirement on flare, it becomes a phase-0 engine task and the 10M
turn moves behind it. SGLang is not an option here: the serving engine for this
pack is flare, and the SGLang numbers exist only as evidence that DCP is a real
lever when the engine implements it.

## 1. What counts as a pass

One request, prompt counted by the served tokenizer at **10,485,760 tokens**
(the YaRN ceiling, 160 × 65,536), asking for three things in one answer:

1. a 6-digit passkey buried at 50% depth (needle);
2. a 20-line table reproduced exactly (transcription — NIAH cannot see a 3%
   regression, this can);
3. one tool-call JSON object that parses and names the right function.

Pass = all three, no node reset, no guard trip, no OOM. Record TTFT, prefill
t/s, decode t/s, per-node ACPI/GPU peaks, min `MemAvailable`, engram counters.
A needle-only pass is not a pass.

## 2. Path A: the pack

### 2.1 Only `config.json` changes in the checkpoint

The base checkpoint ships YaRN factor 16 over a 65,536 original window
(= 1,048,576). The pack carries factor 160 and a 10,485,760 window:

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

Everything else stays byte-identical: shards, `model.safetensors.index.json`
(`total_size` unchanged at 510,286,023,000), tokenizer, encoding assets. b12x's
`Rotary` reads the config, so this is load-bearing, not cosmetic.

### 2.2 The pack directory — hardlinks, no 510 GB copy

Per node, clone the HF repo directory and give it a revision named `10m`:

```bash
HF=/home/nick/.cache/huggingface/hub
SRC=$HF/models--rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated
DST=$HF/models--rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated-10m
rm -rf "$DST"
cp -al "$SRC" "$DST"                      # blobs hardlinked; snapshot symlinks preserved
mkdir -p "$DST/snapshots"
cp -a  "$SRC/snapshots/3e7ce9e71142ee821de23c87e72f97f34c374bd8" "$DST/snapshots/10m"
rm -f  "$DST/snapshots/10m/config.json"   # break the symlink to the old blob
# write the patched config.json as a regular file
```

Cost: one config file plus inodes. The snapshot symlinks still read
`../../blobs/...`, which now resolve inside the new repo directory.

Container path (prep mounts `$HF_HOME` at `/home/flare/.cache/huggingface`):

```
/home/flare/.cache/huggingface/hub/models--rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated-10m/snapshots/10m
```

Create it on all four nodes before prep; verify `model.safetensors.index.json`
`total_size` and one shard's size against the original.

### 2.3 Recipe changes (recipes repo, `build10M`)

The declaration path already exists in the engine: `Checkpoint.context` plus
`Recipe.inspect_replacement(metadata_dir, replacement)`, called for an
unregistered checkpoint directory. `deepseek41` simply has no hook, so a
directory falls back to the recipe's 1,048,576. Add one:

```python
def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Let a checkpoint directory's config.json declare its own serving window."""
    try:
        raw = json.loads((Path(metadata) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    text = raw.get("text_config", raw) if isinstance(raw.get("text_config"), dict) else raw
    limit = text.get("max_position_embeddings")
    if type(limit) is not int or limit <= 0:
        return None
    return replace(replacement, context=limit)
```

and pass `inspect_replacement=_inspect_replacement` in `RECIPE`. Imports: `json`,
`Path`, `replace` (`Path` and `replace` are already in the file).

The second change is the hardcoded guard in
`hyperflare_recipes/recipes/deepseek41/bootstrap.py`:

```python
# line ~293
if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
    raise ValueError("DeepSeek context must be 128-aligned in [128,1048576]")
```

Raise it to the actual ceiling and keep the message honest:

```python
MAX_CONTEXT = 10_485_760   # 160 x 65,536; the YaRN the 10M pack bakes
...
if not PAGE_TOKENS <= self.context <= MAX_CONTEXT or self.context % PAGE_TOKENS:
    raise ValueError(f"DeepSeek context must be 128-aligned in [128,{MAX_CONTEXT}]")
```

`sm103.py` carries its own 1M bound; the Sparks are SM121 and never take that
path, so leave it unless a SM103 lane is in scope.

`validate_max_position_embeddings` reads the pack's config and passes at
10,485,760. `Checkpoint.__post_init__` accepts it (64-aligned, < 2^31,
% 128 = 0).

### 2.4 Docker/build changes — the `build10M` source must actually go in

`Dockerfile.serve` currently does:

```dockerfile
ARG FLARE_REPO=https://github.com/NVIDIA/hyperflare-inference.git
ARG FLARE_REF=main
RUN git clone --depth 1 --branch "${FLARE_REF}" "${FLARE_REPO}" /src
```

`build10M` exists on the private Gitea mirror, not on that upstream, and
`hf-lane build` forwards only `FLARE_REF`. Two consequences: the image cannot
be pinned to `build10M` by the current path, and a shallow `--branch` clone
cannot take a raw SHA.

Change both sides. `Dockerfile.serve`:

```dockerfile
# Source is staged by bin/hf-lane from the build10M worktree; the fallback
# clone keeps a bare checkout buildable.
COPY . /ctx
RUN set -eux; \
    if [ -d /ctx/flare-src ]; then cp -a /ctx/flare-src /src; \
    else git clone --depth 1 --branch "${FLARE_REF}" "${FLARE_REPO}" /src; fi
```

`bin/hf-lane cmd_build` stages the inference worktree (46 MB without `.git`)
into `$ctx/flare-src` after the recipes tar, and tags the serve image as
`hyperflare-lane:local` before the prepare build. That tag is load-bearing:
`Dockerfile.prepare` has

```dockerfile
COPY --from=hyperflare-lane:local /usr/local/bin/flare /usr/local/bin/flare
```

so without the tag the prepare image keeps an old binary donor. Order: serve →
tag `hyperflare-lane:local` → prepare.

The controller-image branch of `cmd_build` (native x86 on orch) also needs a
staged context: build it from a `mktemp -d` context holding the recipes tree
plus `flare-src`, not from `$ROOT`, or it falls back to the upstream clone.

**Version skew to record:** `uv.lock` pins the *prepare CLI* (`ignition`) to
`github.com/NVIDIA/hyperflare-inference.git` `main@c513e46a`, not to the staged
tree. Path A does not need engine changes — the context guard and the hook are
in `hyperflare_recipes` — so the skew is acceptable for the first attempt, but
it belongs in the lane journal. If a prepare-side `build10M` feature is ever
needed, install the staged tree over the lock (`uv pip install --no-deps -e
/work/flare-src`) rather than silently mixing.

### 2.5 Lane profile

`hf-lane` sources `conf/lane.env`; add one line to allow a profile override:

```bash
[[ -f ${LANE_ENV:-$ROOT/conf/lane.env} ]] && source "${LANE_ENV:-$ROOT/conf/lane.env}"
```

New `conf/lane.10m.env` (1M lane untouched):

```bash
CORE=/home/nick/flare-runtime/dsv41f-ablit-tp4-10m-b2048
CORE_DIR=/home/nick/flare-runtime
EXPORT_MODEL=/home/flare/.cache/huggingface/hub/models--rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated-10m/snapshots/10m
EXPORT_CONCURRENCY=3          # new: plan concurrency, not serve concurrency
MAX_CONCURRENCY=1             # one turn at serve
KV_CACHE_LIMIT=context
KV_PAGES=100000               # prep pool cap; runtime grows from budget
CHUNK=2048
GRAPH_BUDGET=18
MEMORY_LIMIT=-16g
GUARD_FLOOR_GIB=6             # 10M guard math: 8 GiB floor cuts at 8.7-9.7M tokens
GUARD_TEMP_C=95
MTP_DRAFT_TOKENS=7
EMBEDDING_TABLE_CACHE=1G
```

`cmd_prep` changes:

```bash
local conc=${EXPORT_CONCURRENCY:-$MAX_CONCURRENCY}
local model=${EXPORT_MODEL:-$ALIAS}
local export_cmd="... ignition export $model ... --max-concurrency $conc ..."
```

and `validate-model` is skipped when `EXPORT_MODEL` is a directory (the host
path and the container path differ by design).

**Why the core is local:** spark1's root is 3.7 T with 1.1 T free after the old
cores were deleted. The export cache entry (~472 G) and the packed core (~472 G)
fit with ~156 G to spare. `~/.cache/flare` still holds the 474 G rank-core cache
from the 1M lane; the new export writes its own selector entry, so the old cache
is dead weight. Clearing it before export buys ~630 G of margin. That delete is
one command and is not done yet — it needs your word.

### 2.6 Prep / export

```bash
LANE_ENV=conf/lane.10m.env bin/hf-lane prep --ranks 4
```

- Rendezvous `10.0.0.133:29800`; chunk 2048; concurrency 3; TP4.
- `ignition export` runs rank 0 on spark1 and peers join on spark2-4.
- Expect ~45–60 min (compile + convert; the 1M pack was ~40 min).
- Verify the packed core's manifest reports `max_sequence_tokens` =
  10,485,760 before anything is served.

### 2.7 Serve

```bash
LANE_ENV=conf/lane.10m.env bin/hf-lane up
```
If the core is absent on rank zero, `up` downloads `CORE_REPO` there first.

- Health poll is 2,400 s cold; poll `/health` yourself (the `sparkrun` lesson:
  exit 0 is not health).
- Rank args become `--max-concurrency 1 --kv-cache-limit context
  --memory-limit=-16g --mtp-draft-tokens 7 --embedding-table-cache-size 1G`.
- Expected runtime pool: ~224,824 pages / 28.8M tokens / 23.85 GiB per rank
  (the 12-05 measurement) against the 81,920 pages the 10.49M turn needs.
- Check `flare_total_kv_pages` and the model's context length before sending.

### 2.8 Thermal and guard policy for the run

This is the actual risk, not the page arithmetic:

- spark1 (rank 0) reset in 3 of 4 single-shot 512k prefills at 57–64 s in,
  ~240–265k deep, at 89–91 °C ACPI (firmware throttle 93–95 °C).
- A 10.49M prefill at the measured 3.5–4.2k t/s is **42–50 minutes** of
  sustained load on that rank.
- Cold start: all four ACPI ≤60 °C, spark1 gate 62 °C.
- **Lock clocks for the run** — `sudo nvidia-smi -lgc 1800,1800` on all four
  (the only heat lever that worked); `-rgc` afterwards.
- Guard: `GUARD_FLOOR_GIB=6`, `GUARD_TEMP_C=95`, 1 Hz sampling; monitor mail on.
- Abort the turn at 92 °C or on any node reset; do not "ride it out".

### 2.9 Two 10.49M attempts

Both modes are in scope, run in this order, each from a cold soak.

**A. Single shot.** One request carrying the full 10,485,760-token prompt plus
the question, `max_tokens 768`. This is the honest test: 43–50 minutes of
prefill on rank 0. Use `bench_lane.py --mode single`, but add an exact-count
pass first — the current builder rescales once and can land over the ceiling.
Target 10,485,760 counted tokens through `/v1/messages/count_tokens`,
adjusting by the measured ratio until within ±256; if it will not converge,
land at 10,484,736 (one page under) rather than over. HTTP read timeout
≥3,600 s, client budget 4,000 s.

**B. Staged with cooldowns.** The driver already exists at
`~/dev-data/hermes/hyperflare-bench/needle-staged-20261205-215702Z/needle_staged.py`
— it is the 12-05 harness, not scratch. Against the 10.49M target:

```
--sizes 10485760 --first 262144 --step 262144 --boundary 262144 \
--max-burst-s 70 --cooldown-min 120 --cooldown-factor 1.5 \
--budget-cap 300 --abort-temp 93 --stop-temp 92 --shrink-temp 90 \
--abort-avail-gib 10 --wait-for-lane 14400
```

Forty stages of ~262k (the qualified single-shot envelope), ~65 s prefill +
~120 s cooldown ≈ 2.2 h, then the question answered against a fully cached
prefix. Two fixes are required before it runs:

1. **Final-request guard.** The 12-05 stop was the harness passing a fixed
   `allowed=8192` to the final request while the server legitimately prefilled
   10,240 (the uncached tail). On the final call pass `allowed=doc.n` and let
   only the temperature/time guard cut it; a cache miss is a result, not a
   crime.
2. **Exact target.** The harness targets by words × learned tokens/word. Land
   the full document at 10,485,760 counted tokens (or 10,484,736) before the
   final, and verify with the last stage's reported `prompt_tokens`.

Order: A first (cold, ~45 min), then a full cool-down and B (~2.2 h). If A
resets the head or trips the 92 °C stop, record the failure curve and run B —
do not retry A hot. If B's cache fails to carry (`cached < previous prompt −
2,048`), stop: staging is not viable on this engine and the turn is A-only.

### 2.10 Ladder and stop rules

1. 4k smoke on the new core — health, served name, context length.
2. **262,144** — the rung already qualified 7/7; proves the pack is
   byte-correct.
3. **1,048,576** — first proof of factor 160 beyond the old ceiling.
4. **2,097,152** — cold single shot if the thermal curve allows.
5. **4,194,304** — staged if 2M was hot.
6. **8,388,608** — staged.
7. **10,485,760** — both attempts per §2.9: single shot first, staged with
   cooldowns second.

Each rung: needle + 20-line transcription + tool-call JSON, plus the thermal
and memory curve. Stop on: guard trip, node reset, two consecutive rung
failures, or spark1 ACPI >92 °C.

## 3. Path B: what DCP2/4 would take on flare

**Current truth, checked in the `build10M` tree:** `deepseek41` has no
`context_parallel` parameter. `ContextParallelParameters` (and `--dcp-size`)
are wired into `glm53` and `kimi3/kimi31` only. The only DCP-shaped code in
`deepseek41` is `row_shard_attention`'s `DcpAllToAll` channel, and that path
returns `None` when the preparation spans hosts (`coordinator.spans_hosts`),
i.e. it is single-host prefill attention, not decode context parallelism.
There is no branch in either repo with a DeepSeek DCP implementation.

**Arithmetic if it existed** (890 B/token → 445 B at DCP2 → 222.5 B at DCP4):

| DCP | Bytes/token/rank | Pages/rank for 10.49M | Page tokens |
| --- | --- | --- | --- |
| 1 | 890 | 81,920 | 128 |
| 2 | 445 | 40,960 | 256 |
| 4 | 222.5 | 20,480 | 512 |

Reach is already covered without it; the real wins are per-rank attention
work during the 45-minute prefill (heat and wall time) and headroom for more
than one 10M sequence.

**Port surface** (reference: `glm53/dcp.py` 543 lines, `kimi3/dcp.py` 154,
`glm53/mla.py` 1,019, `glm53/stack.py` 796):

- `deepseek41/recipe.py`: add the parameter group and page-token scaling.
- `deepseek41/bootstrap.py`: `ContextShards`, page geometry, cross-host
  context gather, attention query gather + LSE combine, Engram hash-id
  sharding by CP rank, draft/verification interactions.
- New `deepseek41/dcp.py` adapted from GLM's placement, but DeepSeek's MLA
  record geometry differs from GLM's latent + C4 index pools.
- Qualification: byte-exact attention vs DCP1 on a short prompt, then the
  same ladder with DCP2 and DCP4.

The transport is the good news: `glm53`'s DCP already carries a cross-host
RoCEnante varlen gather and ring (`PreparedContextGather`, `remote=True`);
Kimi's is CUDA-IPC peer pull on one host. A DeepSeek port would reuse the GLM
ring rather than invent a wire. The hard part is DeepSeek's own MLA/sparse
attention and Engram ownership, not the transport.

Estimate 3–6 weeks of focused engine work plus qualification, with correctness
risk concentrated in attention and Engram ownership. It is not a pack change.

## 4. Why SGLang is not a path here

You asked the right question. SGLang cannot serve a flare pack: the pack is an
Ignition-prepared core for the flare binary, and the SGLang lane consumes a
different checkpoint/repack (NVFP4, Engram prepack, `DSV41_*` env) through a
different runtime. The SGLang numbers appear in this document for one reason
only — SGLang is the one implementation in the fleet where DCP exists, so it is
the evidence that DCP is a real lever (CP2 halves the KV, CP4 quarters it)
rather than a theoretical one. It is not a fallback for this attempt, and it is
out of the pack.

The same arithmetic in flare terms is §3: DCP2/4 would halve/quarter the page
cost and the per-rank attention work, but it has to be built for `deepseek41`
first. The 10M turn does not depend on it.

## 5. Open question for you

**DCP:** is DCP2/4 a hard requirement on flare — schedule the port (§3) and
hold the 10M turn behind it — or do we take Path A now and revisit DCP after
the turn? A reaches 10,485,760 without DCP; the port buys prefill speed and
heat margin, not reach.

## 6. File-by-file change list (Path A)

| File | Change |
| --- | --- |
| `hyperflare_recipes/recipes/deepseek41/recipe.py` | `inspect_replacement` hook (context from config) |
| `hyperflare_recipes/recipes/deepseek41/bootstrap.py` | context guard 1,048,576 → 10,485,760 |
| `docker/Dockerfile.serve` | `COPY . /ctx` + staged `flare-src` or clone fallback |
| `bin/hf-lane` | `LANE_ENV`, stage inference worktree, tag `hyperflare-lane:local`, staged controller context, `EXPORT_CONCURRENCY`, `EXPORT_MODEL`, skip `validate-model` for a directory |
| `conf/lane.10m.env` | the 10M profile above |
| `docs/10m-pack-spec.md` | this file |
| engine (`hyperflare-inference-ref`) | **none for Path A**; the context cap and hook are recipe-side |
| checkpoint | patched `config.json` only; shards untouched |

## Night status — 2026-12-11 10:07 PM EST

Stopped cleanly with no containers running on any Spark. The images and cache
work landed; the export did not.

**Built and verified**
- `hyperflare-prepare:local` (new recipe: pack declares `context=10,485,760`;
  1M pack still resolves to `1,048,576`) on all four nodes.
- `hyperflare-lane:local` new serve image on all four nodes.
- Native `hyperflare-controller:local` built on orch (`0086c9870ff8`), fixing
  the `docker.sock` permission failure by building under `sg docker`.
- All four nodes: `sync` + `drop_caches` via sudo askpass. MemAvailable went
  from 23–35 GiB to ~120 GiB; Cached ~0.2–0.3 GiB. The SGLang page cache was
  the missing memory; cgroup accounting had understated it.

**Export attempts (TP4, chunk 2048, concurrency 1)**
1. Export at concurrency 3 failed in forward compilation: 19,600 MiB host
   memory available vs 17,408 MiB headroom; 15 missing forwards, no capacity
   for a compiler. The c=3 plan also guaranteed only 7,877,760 tokens.
2. Export at concurrency 1 (correct: `guaranteed_tokens` exactly 10,485,760,
   headroom 1 GiB) loaded weights and allocated state, then failed in
   `_prepare_speculation_catalog` with:

   `ValueError: RoCE reductions require contiguous BF16 16-byte packs within the runtime's capacity`

   at `hyperflare_recipes/components/collectives.py:427`, via
   `PreparedAllReduce` in `components/packed_speculation.py:56`.

3. Retried after clearing the root-owned `kernels/forwards` and
   `kernels/triton` caches; same speculation-catalog error. This is a real
   10M packed-speculation capacity limit, not a stale cache and not host OOM.

**Next lever**
Disable packed speculation for the one-turn 10M export (then the validation
AllReduce that exceeds the runtime's 16-byte pack capacity is not built), or
raise that collective capacity. **At this point in the record** the needle ladder
had not run and no core had been written; the `f5a7334` fix and the runs below
superseded this paragraph. `conf/lane.10m.env` was left at
`EXPORT_CONCURRENCY=1` (uncommitted one-line change from `8f19d62`).

## Final status — 2026-12-13 3:35 PM EST

The packed-speculation fix (`f5a7334`) cleared the export. The 472 GiB core was
built and served, and a cold single-shot request completed without warm-up,
self-test, or staged prefixes.

**Run result**

| Field | Value |
| --- | --- |
| Request | one `/v1/chat/completions`, `stream=true`, `temperature=0`, `max_tokens=768` |
| Prompt tokens | **10,350,539** |
| Cached tokens | **0** |
| Completion tokens | **610** |
| Target | 10,470,000 estimated |
| Context ceiling | 10,485,760 |
| TTFT | **10,690.23 s** (2 h 58 m 10 s) |
| Wall | **10,705.08 s** (2 h 58 m 25 s) |
| Decode | **14.85 s**, **41.0 tok/s** |
| Needle | line **184,819** of 369,640 — **50.0%** |
| Passkey | **`ZQ7-L952EU`** — HIT |
| spark1 peak | **91 °C** ACPI, GPU 73 °C |
| Other peaks | spark2 87 °C, spark3 85 °C, spark4 82 °C |
| Guard | no trip; minimum spark1 `MemAvailable` 23,229 MiB |
| Clocks | **1600 MHz** locked on all four |
| Time guard | 43,200 s, unused |

The model's final answer began with `ZQ7-L952EU` and placed the record between
Record 184819 and Record 184820.

**What this proves**

- A single request can cold-prefill **10.35M tokens** on four Sparks at TP4
  with `cached_tokens=0`, no warm-up, no self-test, and no staged prefix.
- The 10M-ish context works through the OpenAI-compatible API and returns the
  correct needle at 50% depth.
- The lane survives the run: no node reset, no heat-guard trip, no OOM. The
  final `spark1` peak was 91 °C at 1600 MHz.
- Average prefill was **968 tok/s** (10,350,539 / 10,690.23), well below the
  3.5–4.2k tok/s short-context number; long-context attention dominates the
  wall time. The run took **2 h 58 m**, not the 43–50 minutes projected in
  §2.8.

**What this does not prove**

- It is **not** the three-gate acceptance in §1. Only the needle was present;
  the 20-line table transcription and tool-call JSON were not sent.
- It did **not** land exactly at 10,485,760. It landed 135,221 tokens under,
  leaving room for the 768-token output and estimator error.
- It did **not** run at 1800 MHz. The 1800 MHz attempt was cut at 92 °C after
  2,134,016 tokens; the successful full run used 1600 MHz and peaked at 91 °C.
- It does not qualify multi-turn reuse, concurrent requests, restart/reload, or
  a second 10M request against the retained prefix.

**Next**

1. Decide whether needle-only is the acceptance gate or run the full §1
   three-gate request (needle + exact 20-line table + tool-call JSON).
2. If exact ceiling is required, drive the target with the served tokenizer to
   within ±256 of 10,485,760 minus the output budget; do not cross it.
3. Decide 1600 MHz as the operational clock or qualify 1800 with a real thermal
   margin. Do not claim 1800 from the short 1M run.
4. Keep the lane profile at `EXPORT_CONCURRENCY=1`; c=3 caps the guaranteed
   context at 7.83M and leaves too little host memory for forward compilers.
5. DCP2/4 remains optional engine work; it buys prefill speed and heat margin,
   not reach.

The detailed architecture and change report is
[`docs/10m-final-report.md`](10m-final-report.md). Raw evidence is
`/home/nick/dev-data/hermes/hyperflare-bench/needle-10m-single-20261213-173700/results.json`.
