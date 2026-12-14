# Four-Spark lane runbook

Operating procedure for serving `deepseek-v4.1-flash-abliterated` at TP4 across
four DGX Sparks with Hyperflare. Containers throughout: one agent container per
node, rank processes inside it, and an Orbit controller container on a host with
no model GPU (`orch`).

Qualification status to keep in view: this recipe prepares multi-host TP4 cores
on SM121, and the ring transport is qualified only for GLM-5.3 Flash on four
Sparks. **DeepSeek V4.1 multi-host is unqualified**, so the first launch is a
test, not a commissioning.

## Roles

| Host | Runs | Why there |
| --- | --- | --- |
| orch (10.0.0.222) | `flare orbit` controller, `hf-lane`, bench | Controller needs no GPU and must not compete with the lane for unified memory |
| spark1–spark4 | one `hf-agent` container each, one TP rank each | Ranks need the GB10, the CX7 port, and the checkpoint |

Rank zero is `NODES[0]`. It owns the HTTP surface on port 8000 and distributes
peer core shards. On a cabled ring the node order must follow the physical
cables; on a switch, order is free.

## Prerequisites, once

1. Docker with nginx-container-toolkit on all four Sparks and on orch, and an
   account that can reach `/dev/infiniband` (`rdma link show` as that user).
2. CX7 links up with IPv4 RoCEv2 GIDs on a shared subnet. `flare doctor` checks
   this per node; the ring needs neighbour cabling and a switch, or direct
   cables in ring order.
3. The abliterated checkpoint in every node's HF cache:
   `rumplestilzken/DeepSeek-V4.1-Flash-1017-abliterated` at revision
   `3e7ce9e7`. Each node needs ~480 GB free plus ~310 GB for its core payloads.
4. SSH trust from orch to all four nodes, key-based.
5. `conf/lane.env` from `conf/lane.env.example`, with `CORE` pointed at the
   exported path.

Preflight creates `CORE_DIR` and the agent cache on every node, and `RUN_DIR`
here, because their absence is a missing output path rather than a fault.

The controller needs neither the checkpoint nor the core. Orbit takes a core as
`NODE:/path`, and `hf-lane` passes `spark1:$CORE` unless this host already has
that path, so the source node reads the core in place and the controller only
relays. A bare path would instead be staged from here, and 306 GB does not fit
on this host's disk.

The abliterated checkpoint is advertised under the base model name,
`DeepSeek-V4.1-Flash`, so a client configured for the base keeps working when
the lane serves abliterated weights. `/v1/models` therefore does not tell you
which weight set is loaded; `hf-lane status` and the core path do.

## One-shot bring-up

The step commands below exist for control. The consolidated path is:

```sh
bin/hf-bringup.sh check          # preflight only
bin/hf-bringup.sh                # checkpoint, build, pair, export, agents, group, monitors, smoke
bin/hf-teardown.sh               # evidence bundle, then stop everything
```

`hf-bringup.sh` is idempotent: a cached checkpoint, built images, an existing
core, and running agents are reused, and only `--force-prep` rebuilds a core.
It refuses before starting anything if a node is short on disk or memory.

`hf-teardown.sh` captures what can only be read from a live lane — metrics,
5,000-line rank logs, per-node memory pressure and kernel state, the group
history — then stops monitors, the group, and the agents, and writes a tarred
bundle indexed by `EVIDENCE.md` under `RUN_DIR`. Nothing is deleted;
`--collect-only` leaves the lane running, `--keep-agents` leaves agents up for an
immediate restart.

## Build

```sh
bin/hf-lane check                # nothing changes; refuses on a short node
bin/hf-lane build                # build both images on spark1, ship to peers
```

`build` streams this repository to `BUILD_HOST` (default `spark1`), so the node
needs no checkout, compiles the `flare` binary from
`NVIDIA/hyperflare-inference` at `FLARE_REF` (default `main`) with the RoCE
transport, builds the preparation image from the pinned cu132 index, and loads
both on the other nodes. When the controller host is not aarch64 it also builds
`CONTROLLER_IMAGE` natively: Orbit control runs no ranks and needs no RoCE.
Rebuild after either upstream moves; record the ref in the run note.

## Pair, once

```sh
bin/hf-lane pair
```

Installs an agent identity per node (`--accept-first`; the LAN is the trust
boundary), starts the agents, pairs the controller, and writes the `sparks`
cluster list into `~/.config/flare/orbit.sparks.toml`. Pairing survives container
restarts because `~/.config/flare` and `~/.cache/flare` are bind mounts.

## Prepare the core

Nothing is served until a core exists for this TP size and shape.

```sh
bin/hf-lane prep --ranks 4
```

Runs `ignition export` on rank zero and `ignition join` on the other three, all
in the preparation image. Kernel autotune, forward compilation, and CUDA-graph
capture happen inside that one job. Expect hours, and expect it to fail the
first time on something — it is the largest single step.

The export bakes: the prefill chunk (8192 by default here), `max_concurrency`,
and the context ceiling. **Changing any of them means a new export.**

## Start and stop

```sh
bin/hf-lane up --dry-run         # print placement and flags, start nothing
bin/hf-lane up                   # fetch the core if missing, then agents/group and /health
bin/hf-lane down                 # stop the group, then the agents
```

`up` waits up to 10 minutes for `/health` on rank zero and prints `/v1/models`
on success. It exits non-zero with a log pointer on timeout.

Only one group per GPU can run; a second `up` without `down` is refused by the
agents, not by this script.

## Watching

```sh
bin/hf-lane status               # one snapshot: health, memory, NVRM count, engram hits
bin/hf-lane monitor              # the same, every 5 s, with ALERT thresholds
bin/hf-lane logs spark1          # follow an agent's ranks
```

`monitor` alerts on `MemAvailable` under `MEM_FLOOR_GIB` (default 6 GiB) and on
more than `NVRM_DELTA_LIMIT` (default 200) new `NV_ERR_NO_MEMORY` lines per
interval. Both matter on GB10: the driver fails below userspace, so a memory
floor is the only early warning userspace gets.

Serving metrics live at `/metrics` and `/metrics?format=json` on rank zero.
Engram counters are `flare_engram_*`: gather nanoseconds, cache hits, misses,
evictions, prefetch rows loaded. A rising miss rate with a flat hit rate means
the row cache is too small for the working set.

## Benchmark

```sh
bin/hf-lane bench --mode ladder --to 65536
bin/hf-lane bench --mode single --prompt-tokens 1048576 --max-tokens 64
bin/hf-lane bench --mode concurrency -n 8 --prompt-tokens 4096
bin/hf-lane bench --mode needle --to 262144
```

Every prompt is unique, so a rung measures the engine and not the prefix cache.
Prompt occupancy is read from `/v1/messages/count_tokens`. `--overhead-s` (0.183
default) is subtracted from TTFT before the prefill rate is computed; set it to
0 for the raw figure.

Numbers to compare against the SGLang lane: 4,259 t/s prefill at 1M cold, 331 s
TTFT, 45–95 t/s decode, 8/8 needle recall. This bench's per-rung JSON is the
record; keep it under `RUN_DIR`.

## Failure order

1. **Rank zero does not answer `/health`** — `bin/hf-lane logs <rank0>`; the
   usual cause is a missing core, a truncated core, or a checkpoint the node
   does not have. A failed collective invalidates the run; nothing retries.
2. **One node is short on memory at load** — the plan fit at export, but the
   node has other work. Stop the group, re-export with lower `max_concurrency`
   or a higher `[memory] reserve`.
3. **`RoCE endpoint record has no PCIe link field` / GID errors** — mixed
   serving builds or mixed route planners. Rebuild all four from one `FLARE_REF`.
4. **Node wedged** — `MemAvailable` collapses and ranks stop. The agent does not
   reboot the host. `docker rm -f hf-agent` on that node, then `up`.
5. **Everything is slow and engram misses climb** — the row cache is starved;
   raise `EMBEDDING_TABLE_CACHE` or cut `MAX_CONCURRENCY`.

## Rolling back to the SGLang lane

`~/bin/stop-containers.sh` first (the sparkrun lane and this one share port 8000
and the four hosts), then the sparkrun recipe as before. This lane holds no state
outside `CORE_DIR`, the HF cache, and `~/.config/flare`.

## Known gaps

- The recipe's multi-host path is unqualified on DeepSeek V4.1; see
  `docs/10m-lane.md` for the context ceiling and the reasoning.
- Preparation is single-shot and not resumable. A failed export restarts from
  the checkpoint read.
- `hf-lane prep` passes `--hosts` as a space-separated list; confirm against
  `ignition export --help` on the pinned ref before the first run, because the
  flag's shape has changed once already.