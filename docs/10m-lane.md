# The 10M lane: possible, at the cost of concurrency

**Verdict: not impossible on Hyperflare.** The 10M target is unreachable at the
recipe's default concurrency and comfortable at three or fewer. This is the
first stack on this fleet where that is true, and the reason is structural, not
a tuning difference.

## Why the SGLang verdict does not carry over

The 2026-11-16 conclusion was that no `mem_fraction_static` value both sizes a
10.49M pool and leaves the driver its 8 GiB, and that the ~98 GB per-node
resident constant was the term to attack. Both of those terms are different here:

| Term | SGLang NVFP4 lane | Hyperflare |
| --- | --- | --- |
| Per-token KV | 1,670.75 B, replicated | **890 B** (`page_bytes` 113,920 per 128-token page) |
| Weights + runtime constant | ~98 GiB/node | **71.4 GiB/node** (306.6 GB device shards ÷ 4) |
| Memory model | fraction of total, no driver slack term | supply = free − headroom − explicit reserve |
| Sweet spot | `mem_fraction_static` 0.86–0.93, missing by 5–6 GiB | fits at 3 concurrent, fails at 4 |

The per-token figure is the decisive one: MLA latent pages here are compressed
and indexed by the engine's own layout rather than a full per-layer latent, so
a 10.49M context costs **8.69 GiB of pages**, not 17.5.

## The arithmetic

Fixed cost per rank is 71.4 GiB of weights plus 8 GiB of graph reservation plus
~200 KiB of state rows. Supply is `MemAvailable` at load, minus headroom, minus
the `[memory] reserve` of 8 GiB. Heap at 120 GiB available, chunk 8192:

| Concurrency | Fixed | Left for pages | Max single-request context |
| --- | --- | --- | --- |
| 1 | 79.4 GiB | 31.1 GiB | 37.5 M |
| 2 | 79.4 GiB | 31.1 GiB | 18.7 M |
| **3** | 79.4 GiB | 31.1 GiB | **12.5 M** ✓ |
| 4 | 79.5 GiB | 31.0 GiB | 9.4 M ✗ |
| 8 | 79.6 GiB | 30.9 GiB | 4.8 M |
| 32 (default) | 80.1 GiB | 30.4 GiB | 1.18 M |

Read the last row carefully: **at the recipe default of 32 concurrent requests,
the planner serves 1.18M — barely past the current 1M lane.** 10M without
dropping concurrency is the same trap the SGLang lane fell into.

`--kv-cache-limit context` caps the pool at one context's worth of pages
regardless of active count [helios `page_ceiling`], which is the right serving
policy for a lane whose job is single long turns: the pool stays 8.7 GiB and
concurrency is what degrades, not the reachable context.

## What has to change to run it

1. **Config.** The base config declares `rope_scaling` yarn factor 16 with
   `original_max_position_embeddings` 65536 and `max_position_embeddings`
   1048576. A 10M lane needs factor 160 and `max_position_embeddings`
   10485760. Only `config.json` changes; shards are untouched, and the
   index `total_size` stays identical. b12x's `Rotary` reads the config, so the
   patch is load-bearing, not cosmetic.
2. **A declared context.** `Checkpoint.context` overrides the recipe's
   `context`; a 10M declaration is a `Checkpoint` entry or a local directory,
   not a code change. A local directory also needs its shards reachable — hard
   links to the cached snapshot are enough.
3. **Concurrency ≤ 3 at export.** `max_concurrency` is baked into the core; the
   plan's `context` is `min(declared, pages // concurrency × 128)`, so exporting
   at 32 silently bakes a smaller ceiling.
4. **`--kv-cache-limit context` at serve.**

## What is still unknown

- **Quality past 1.04M is unmeasured.** Factor 160 is 160× the 65,536 training
  window; the only evidence at any depth here is the SGLang ladder's 8/8 at 1M
  and 2M. The NIAH test saturates, so it cannot show a small regression.
- **Prefill time.** At the SGLang measured 4,259 t/s a 10.49M prompt is ~41
  minutes; the engram path is disk-bound at that depth, so treat 41 minutes as a
  floor and measure the first rung before trusting it.
- **Engram read volume.** 8.1M lookups spread over four ranks is ~2M reads of
  264 B per rank against a 1 GiB row cache on a ~51 GB per-rank slice. That is
  roughly a 2 % cache footprint; expect the hit rate to be low and the prefetch
  path to matter. `flare_engram_*` metrics are the instrument.
- **Pool fragmentation at depth.** 10M at concurrency 1 needs one contiguous
  82k-page run. Whether the allocator delivers that under a real ladder is what
  the 4M rung is for.

## Order of work

1. 1M on the default 32-concurrency core — the shape the fleet has validated.
2. Ladder 2M → 4M → 8M on a **concurrency-2** export, `--kv-cache-limit context`.
3. Only then 10.49M. The curve is the deliverable; the endpoint is a number.

An 8M pass proves nothing about 10.49M — but here, unlike the SGLang lane, the
gap between them is a straight line in the same table rather than a wall
somewhere outside the window.