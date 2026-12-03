# Engram path review (deepseek41)

Reviewed against the recipe's Engram implementation and its Helios reader, before
committing to this lane. Summary: **the design is sound and materially better
suited to four Sparks than the SGLang prepack it replaces**, with four caveats
that are workload limits rather than defects.

## What the path does

`engram.py` binds each of the two Engram layers (ids 1 and 14) directly to
checkpoint spans: `FileSource(snapshot / shard, offset, rows × columns)` for a
`F8_E4M3` (rows, 256) weight plane and an `F8_E8M0` (rows, 8) scale plane. The
tables are never rewritten. Geometry is rebuilt from the tokenizer's compressed
vocabulary and cross-checked against `engram_num_embeddings` and
`engram_compressed_vocab_size`, so a mismatched checkpoint fails at prepare
rather than serving wrong rows.

Ownership is by **head**, not by row range: `EmbeddingHeadPartition` interleaves
the 24 heads across ranks, gives each rank its contiguous row ranges only for
the heads it owns, and maps every head to a local cursor (unowned heads carry
−1). At TP4 each rank owns 6 heads and stages 6 hash channels; lookups scale down
with rank count instead of every rank reading every row. The interleave requires
`24 % world == 0`, so TP3, TP4 and TP6 are legal and TP5 is not.

`PreparedEngram` then either projects locally and all-reduces (small prefills) or
gathers the 6144-column activations and runs one full projection (`>= 512` tokens
on PCIe DMA, or a RoCE row-sharded prefill with a full projection). The comment
at the branch is explicit that the two paths are not bit-identical across that
512-token boundary — full projection accumulates in FP32 before one BF16 round,
the sharded path rounds each rank's partial sum first. That is a real numerical
seam and worth knowing before comparing two rungs that straddle it.

## Why this is better than the prepack it replaces

- **No 95 GiB/rank prepack.** The SGLang lane expanded FP8 rows to a 264-byte
  record store and required a per-rank `prepack.sh`. Here the checkpoint's own
  spans are the table, and the scale plane travels beside the weights.
- **Abliteration does not touch Engram.** The ablation edits `attn.wo_b` and
  `ffn.shared_experts.w2`; Engram tables, projection and mix weights are
  bit-identical to base, so this checkpoint needs no table work at all.
- **The row cache is unified-memory-aware.** Default 1 GiB per host when any
  selected GPU shares host memory (4 GiB on discrete), `--embedding-table-cache-size`
  to override, `0` to disable, and the loader charges it against host storage
  *before* sizing KV pages.
- **Depth has an instrument.** `flare_engram_*` exposes gather nanoseconds, disk
  traffic, hits, misses, evictions, occupancy and prefetch rows, and the graph
  publishes a lookahead mailbox so the reader warms the next chunk's rows while
  the current gather is still running.

## Caveats

1. **Read amplification at depth is the real 10M cost.** ~8.1M lookups over four
   ranks is ~2M 264-byte reads per rank against a 1 GiB cache and a ~51 GB
   per-rank slice — about a 2 % footprint. Expect a low hit rate; the prefetch
   path is the mitigation and `flare_engram_cache_hits_total` is how you tell
   whether it is keeping up. Budget NVMe IOPS, not just memory, for a 10M rung.
2. **The cache is empty at every start.** Entries are not persisted, so the
   first long prompt after a restart pays a full miss run. Do not benchmark
   immediately after `up`.
3. **Two constants are hard-coded**: `pad_token_id = 2` for history padding and
   `token_ids < 129280` as the text/image boundary. Both match this checkpoint's
   vocabulary; a checkpoint with a resized vocab would need an edit, and nothing
   validates it against `vocab_size`.
4. **The 512-token numerical seam** noted above. It is documented in the code,
   not in a test.

## Checked and clean

- Geometry and dtype are validated per tensor before any read (`(rows, 256)`
  `F8_E4M3`, `(rows, 8)` `F8_E8M0`), so a half-abliterated or third-party
  repack fails loudly.
- Row ownership arithmetic covers the table exactly (`offsets[0] == 0`, strictly
  increasing, last bound equals row count) and rejects a world size that does not
  divide the head count.
- The mix mask excludes image and padding positions and honours row sharding, so
  a row-sharded prefill does not inject the wrong residual rows.
- `--embedding-table-storage ram` exists when a lane can afford to hold the table
  rather than stream it.

## Conclusion

Adopt as-is. The first thing to measure on a live lane is `flare_engram_*` hit
rate at 256K and 1M, because that number decides whether 10M is a five-minute
prefill or an hour of disk wait.