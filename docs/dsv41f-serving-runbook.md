# DeepSeek-V4.1-Flash-1017-abliterated — TP4 Spark serving runbook

Reproducible end-to-end: build the packed core on the 4 DGX Sparks, then serve it
on `spark1:8000` as `DeepSeek-V4.1-Flash`. Controller is `orch` (no GPU). All
commands run from `orch` in `~/dev-data/hermes/hyperflare-recipes`, under
`sg docker -c '...'` (orch's shell is not in the docker group).

Status at last run (2026-12-04): **core BUILT; serving group launched, health
not yet reconfirmed after an interrupt.** See "Current state" at the bottom.

---

## Fixed facts

- Fork: `/home/nick/dev-data/hermes/hyperflare-recipes` (engine ref read-only at
  `~/dev-data/hermes/hyperflare-inference-ref`). Git identity
  `rumplestilzken <rumplestilzken@gmail.com>`; every commit carries the hook's
  `Design-Signed-Off-By: Quill (DeepSeek-V4.1-Flash-1017); design-review=6fcc`.
- Checkpoint: `rumplestilzken/DeepSeek-V4.1-Flash-1017-abliterated`
  rev `3e7ce9e71142ee821de23c87e72f97f34c374bd8` (48 shards).
- Packed core: `spark1:/home/nick/flare-runtime/dsv41f-ablit-tp4-b8192`
  (472 GiB = 506,495,612,576 bytes). Served model name: **`DeepSeek-V4.1-Flash`**
  (base name — clients never repoint to the abliterated tag).
- Node identity map (SSH host → orbit node name @ CX7 fabric-A IP):
  - spark1 → `spark-a669` @ 192.168.0.133
  - spark2 → `spark-aaf2` @ 192.168.0.134
  - spark3 → `spark-4f78` @ 192.168.0.135
  - spark4 → `spark-ac3d` @ 192.168.0.136
  Orbit control addresses are `sparkN:29900` (tailscale/mgmt — **orch cannot reach
  CX7**, so control must stay on hostnames). Agents self-name `spark-aXXX`; the
  lane maps SSH host → orbit name via `node_name()` reading `~/.config/flare/orbit.toml`.
- CX7: **both** rails are live 100GbE — fabric A `enp1s0f1np1`/`rocep1s0f1`/`uverbs1`
  /192.168.0.x and fabric B `enP2p1s0f1np1`/`roceP2p1s0f1`/`uverbs3`/192.168.1.x. Prep is
  pinned to fabric A; serve has no selector and takes the alphabetically-first usable
  device (fabric B), so the rank containers map all four uverbs nodes (see fix 4).
  Bulk core distribution follows the RDMA rail devices (verified: peers' fabric-A
  `enp1s0f1np1` RX ~500 GiB during load). Rendezvous 29800 is coordination on the mgmt
  LAN (`10.0.0.133`), not tailscale.
- Kernel/driver are apt-held on all 4 (6.17.0-1026-nvidia + 595.71.05); auto-update
  timers masked. **Do not undo.**

## lane.env knobs that make it fit (all runtime; no rebuild to change values)

    MAX_CONCURRENCY=24     # also sets the graph-budget floor (24 -> >=18)
    GRAPH_BUDGET=18        # FLARE_GRAPH_BUDGET; recipe default 64; 18 = floor at conc 24
    CHUNK=2048             # --prefill-chunk-size; halves the ~17 GB prefill operand arenas
    KV_PAGES=100000        # FLARE_KV_PAGES; ~12.8M-token KV pool (>10M target)
    ROCE_HCA=rocep1s0f1    # fabric A; ROCE_UVERBS defaults to uverbs1

`~/.config/flare/config.toml` on **all 4 sparks** (root-owned dir; write via
`sudo sh -c 'cat > ...; chown -R nick:nick'`):

    [memory]
    reserve = "0"
    [preparation]
    autotune_effort = "off"

## Why these values (memory ladder, 128 GiB/node, ~79 GiB weights/node)

- `reserve=0`: headroom = max(8 GiB floor, reserve+plan_headroom). reserve>0 only
  raises the tuning/compile floor once pages are capped; 0 pins it at the 8 GiB
  floor. This is what lets **tuning** pass.
- Forward compile (`compile_pool.allocate_workers`): one-worker fallback needs
  `available - headroom >= device(2 GiB) + _WORKER_BYTES(2 GiB) = 4 GiB`, i.e.
  `available >= ~12.3 GiB`. `FORWARD_WORKER_BYTES=32 GiB`, `_HEADROOM_BYTES=8 GiB`.
- `KV_PAGES` does NOT help compile (pool is reserved at serve, not prep). Only
  `CHUNK` frees the dominant compile-time memory (prefill/terminal_prefill arenas,
  chunk-scaled). 4096 fell ~2.4 GiB short; **2048** clears compile with ~5 GiB margin.
  graph_budget/concurrency only bought +0.7 GiB (speculative operands are small).
- Re-pack higher (chunk 4096, conc 32, budget 64) later if memory allows — the
  pipeline is proven; those are runtime env.

---

## 1. Build the core  (`hf-lane prep`)

    # clear the serving model + page cache first (prep and a served model cannot coexist)
    bash /home/nick/bin/stop-containers.sh          # sparkrun stop --all + clear-cache
    cd ~/dev-data/hermes/hyperflare-recipes
    sg docker -c './bin/hf-lane prep'                # ~40 min: export (TP4) + convert -> packed core

Stage ladder that must all pass: hosts → admit → connect → inspect → Load weights
(~49 s) → embedding → collectives (~180 s) → graph catalog → **tune** (passes with
reserve=0) → **Compile model forwards** (21 fwds, 4 workers, ~500 s — passes at
chunk 2048) → Warm/capture → Export native cores (~660 s) → **convert** writes the
packed core (~13 min). Ends: `ok core exported ... run bin/hf-lane up`, `PREP_EXIT=0`.

If compile fails `no capacity for a forward compiler (N MiB available, 8192 MiB
headroom)`: free ~ (12288 - N) MiB by lowering CHUNK further (2048→1536).

## 2. Distribute the dev-core publisher profile  (REQUIRED before serving)

The export self-signs with a per-run **local-development** key and writes
`~/.config/flare/development-publisher.json` (+ `development-signing-key.pem`) on
**rank0 = spark1 only**. Every verifier needs that *public profile*: the controller
(orch) AND every serving node. Copy spark1's byte-exact profile to all (root-owned,
mode 600):

    # capture spark1's profile (byte-exact; do NOT use $() — it strips the trailing newline)
    ssh spark1 "docker run --rm --user 0:0 -v /home/nick/.config/flare:/cfg \
      --entrypoint cat hyperflare-lane:local /cfg/development-publisher.json" > /tmp/devpub.json
    install -m600 /tmp/devpub.json /home/nick/.config/flare/development-publisher.json     # orch
    for n in spark2 spark3 spark4; do \
      cat /tmp/devpub.json | ssh $n "docker run --rm -i --user 0:0 -v /home/nick/.config/flare:/cfg \
        --entrypoint sh hyperflare-lane:local -c 'umask 077; cat > /cfg/development-publisher.json'"; done
    # verify identical md5 on orch + all 4 (via a root container: md5sum /cfg/development-publisher.json)

TODO (lane gap): `hf-lane prep`/`up` should copy this profile to the controller and
all serving nodes automatically. Today it is manual.

## 3. Serve  (`hf-lane up`, or the direct command that is known to work)

`orbit run` rejects the self-signed core unless given the verification profile AND
first-use acceptance of the signing key (`--publisher-keys` alone is verification
only; acceptance is a separate `--dangerously-*` step that persists to trust.toml).
The lane's `publisher_trust_flags()` derives the per-core fingerprint from a
`--dry-run` and passes all three flags.

    sg docker -c './bin/hf-lane up'

**KNOWN-GOOD DIRECT COMMAND** (use if `hf-lane up` fails to derive the fingerprint —
see Open bug). Derive the fingerprint, then launch. Memory must be clear first
(`hf-lane down` + `stop-containers.sh`; a failed launch leaves a partial core
staged, dropping free memory below the 71.7 GiB/rank serve requirement):

    # derive THIS core's signing-key fingerprint (agents must be up & ready):
    FP=$(sg docker -c "docker run --rm --network host --user 0:0 \
      -v /home/nick/.config/flare:/home/flare/.config/flare -e HOME=/home/flare \
      hyperflare-controller:local orbit run \
      spark-a669:/home/nick/flare-runtime/dsv41f-ablit-tp4-b8192 \
      --cluster sparks --name hf-lane --dry-run \
      --publisher-keys /home/flare/.config/flare/development-publisher.json 2>&1" \
      | awk '/^Signing key:/{getline;print $1;exit}')
    # last confirmed FP (per-core; re-derive after any re-pack):
    #   d9491050a6d8ca2125f530ca9568f6b8e0a9c6ac3b2e80e263ea513267d734c7

    # launch the group (detached; ranks then load the core over CX7):
    sg docker -c "docker run --rm --network host --user 0:0 \
      -v /home/nick/.config/flare:/home/flare/.config/flare -e HOME=/home/flare \
      hyperflare-controller:local orbit run \
      spark-a669:/home/nick/flare-runtime/dsv41f-ablit-tp4-b8192 \
      --cluster sparks --name hf-lane --detach \
      --publisher-keys /home/flare/.config/flare/development-publisher.json \
      --dangerously-approve-key $FP --dangerously-accept-publisher local-development \
      --host 0.0.0.0 --port 8000 --max-concurrency 24"

Expected: `Signing key accepted for local-development.` then a placement table
(rank0 spark-a669 cached, ranks 1-3 the peers) and
`group hf-lane-<ts>: 4 ranks, rendezvous <ip>:29800`.

## 4. Verify

    curl -s http://spark1:8000/health
    curl -s http://spark1:8000/v1/models        # expect id "DeepSeek-V4.1-Flash"
    # a completion:
    curl -s http://spark1:8000/v1/chat/completions -H 'content-type: application/json' \
      -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
    # group state: ... hyperflare-controller:local orbit ls
    # inspect the core (needs the profile): flare inspect <core> --publisher-keys <profile>

## Stop / reset

    sg docker -c './bin/hf-lane down'            # orbit stop + rm agents
    bash /home/nick/bin/stop-containers.sh       # clear sparkrun + page cache
    # restore the old sparkrun model:
    #   sparkrun run @rumplestilzken/rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated  (tp=4)

---

## Serve-side fixes (2026-12-04 evening) — local IPs + RoCE fabric selection

All committed; `hf-lane up` now drives the whole serve. Four fixes were needed
after the core was built:

1. **Dev-core trust derive under `set -e`/pipefail** (`d8060e5`). `publisher_trust_flags()`
   captured the fingerprint with `fp=$(orbit run --dry-run ... | awk ...)`; the dry-run
   exits non-zero by design, so pipefail+`set -e` killed the subshell and no trust flags
   reached `orbit run` → "core signer is not a configured publisher". Guard with `|| true`.
2. **No tailscale — mgmt-LAN addresses** (orbit.toml, by hand). Node addresses were
   `sparkN:29900` which resolve to tailscale (100.x) → rendezvous was `100.75.54.121`.
   Changed to `10.0.0.13X:29900` (mgmt LAN). orch reaches 10.0.0.0/24 directly
   (`ip route get 10.0.0.133` → `dev enp1s0`), so control+rendezvous are local; bulk
   core transfer still rides CX7 fabric A. Rendezvous now prints `10.0.0.133:29800`.
   (Make cmd_pair write IP addresses to persist this; today orbit.toml was hand-edited.)
3. **core_ref by cluster node, not SSH-host map** (`e5d0716`). With IP addresses,
   `node_name()` could no longer map `spark1`→`spark-a669` (it matched `address="spark1:29900"`)
   and emitted `spark1:/path` → "cannot access core … NODE an orbit node". `rank0_orbit_name()`
   reads the first node of `[cluster.<CLUSTER>]` (that IS rank 0, where the core lives).
4. **SERVE RoCE device: map all four uverbs nodes — never touch host networking**
   (12-04 later, `9fb62b6`). `flare run` has **no** HCA flag or env; it auto-selects the
   alphabetically-first ACTIVE CX7 device that supplies an IPv4 endpoint, which is
   `roceP2p1s0f1` (fabric B, uppercase `P` sorts first). Host map:
   `uverbs0/1` = `rocep1s0f0/f1` (fabric A, 192.168.0.x), `uverbs2/3` =
   `roceP2p1s0f0/f1` (fabric B, 192.168.1.x). Only `uverbs1` was mapped, so
   `ibv_get_device_list` could never contain fabric B → every rank died
   `RoCE transport setup failed: RDMA device roceP2p1s0f1 not found`.
   `B12X_ROCE_HCA` pins **prep** only. **Fix: map uverbs0+1+2+3 in `agent_run_args`** —
   both rails are live 100GbE and either one serves. Verified in-container:
   `ibv_devinfo roceP2p1s0f1` → `PORT_ACTIVE (4)`; `flare doctor` → `2 of 2 active`.

   **Do NOT "fix" this by stripping fabric B's IPv4.** That edits the host netns and
   kills anything bound to both rails — sglang logs
   `ROCE_TP8_READY {"hcas": ["rocep1s0f1", "roceP2p1s0f1"]}`, and a flush took down a
   running serve (12-04, mid-chat). The lane's `mask_unused_fabric` now defaults off
   (`MASK_FABRIC_B=0`) and refuses to run while any container or `:8000` listener exists.

## Current state (2026-12-04 ~23:30) — all code opaque blockers closed; serve awaits free GPUs

- Timeshift checkpoint on all 4 (tag `D`, "pre-hyperflare-serve checkpoint 2026-12-04").
- sglang owns the GPUs on the cluster (user's serve, launched with
  `sparkrun run @rumplestilzken/rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated --trust`).
  It binds **both** CX7 rails; never flush a fabric while it runs.
- With `9fb62b6` (all uverbs mapped) the lane's dry run passes agents, fabric, trust and
  stops only at placement: `gpu 0 has 25.5 GiB free and needs 71.7 GiB` — correct while
  sglang holds the nodes. Full serve = stop sglang (user's call), then `hf-lane up`.

## Stopping (do this correctly)

`hf-lane down` alone is NOT sufficient on a launched group:
  - `orbit stop` is called with `GROUP_NAME` (`hf-lane`) but a launched group is the
    timestamped instance (`hf-lane-<ts>-<hash>`), so stop misses it;
  - agents run `--pid host`, so removing the agent container orphans the rank pids
    (they keep the GPU memory).
Procedure that works: `orbit stop <full instance name from orbit ls>`, then kill
leftover ranks on every node as root (`--user 0:0` procs need sudo):

    for n in spark1 spark2 spark3 spark4; do ssh $n "SUDO_ASKPASS=/dev/shm/.hbap \
      sudo -A pkill -TERM -f 'flare .*--rank'"; done   # then -KILL if anything survives

(The sudo password comes from Vaultwarden item `7f91bf11-0f38-49e5-bd49-8b84dbd11f95`;
stage `/dev/shm/.hbpw` + `/dev/shm/.hbap`, mode 600/700, remove afterwards.)

## Blocker chain (commits, oldest→newest)

668b8ad liburing-dev · (kernel/driver revert+hold) · c4ba7a1 seccomp=unconfined ·
875552d RoCE pin fabric A · 05cfd4b ninja-build · e852979 release_page_cache ·
75fa486 chunk→4096 · 610b6c8 FLARE_KV_PAGES · a27865e reserve=0 + cap 100000 ·
104f16e graph_budget env (bootstrap, wrong site) · 57ec2bc graph_budget env (recipe.py,
authoritative) · d9a98b2 GRAPH_BUDGET=18 · 40b89e0 CHUNK=2048 (clears compile) ·
11cdcf6 node_name map (cluster + core_ref) · d357fce dev-core trust flags in up ·
16939a0 trust-derive retry · d8060e5 trust-derive `|| true` (set -e fix) ·
e5d0716 core_ref via cluster node · 8c255ea hf-lane monitor nvrm_count fix ·
fd02d54 mask step + serve image (ibverbs-providers, iproute2) · 1624f6a mask opt-in
(MASK_FABRIC_B=0) + guard · 9fb62b6 map all four uverbs (fabric B works; the real fix).
No host networking changes are required or permitted.

## Result 2026-12-05 03:15 — TP4 serving on ONE rail

The four-uverbs mapping (9fb62b6) was wrong for serving. What actually happened,
in order, and what fixed it:

1. With uverbs0-3 mapped, `Connect RoCE transport` logged **2 rails per peer**
   and the first startup tuning-graph collective poisoned:
   `RoCE collective on rank 0 timed out waiting for rank 1, HCA 0, at sequence 1`.
   Same failure on fabric A alone at first, because —
2. Reverting to uverbs1 alone (214bbef) was never actually tested: `hf-lane up`
   reused three-hour-old agent containers, which keep the `--device` set they
   were created with. Fixed by labelling agents with an args version and
   recreating on mismatch (`cdb50ac`). Until then every "single-rail" run was
   still planning two rails.
3. With the mask really applied, all ranks died at
   `RoCE transport setup failed: RDMA device roceP2p1s0f1 not found`: fabric
   discovery reads `/sys/class/infiniband`, which `--network host` exposes in
   full even when only uverbs1 is mapped, so the planner named fabric B while
   ibv could not open it.
4. Fix (`a351360`): each node prepares `/tmp/hf-infiniband` holding only the
   fabric-A symlink, mounted over `/sys/class/infiniband` in the agent
   (`HIDE_FABRIC_B_DEV=1`). Discovery, ibv, and the ranks see exactly one
   device; the host keeps 192.168.1.x and nothing on it changes.

Verified run `hf-lane-20261205T025321Z-ceab`:

- `1 rails per peer: rank 1 rocep1s0f1; rank 2 rocep1s0f1; rank 3 rocep1s0f1`
  on all four, and `Start server` on rank zero the same second the peers
  printed `Serving rank N of 4`;
- `/v1/models` → id `DeepSeek-V4.1-Flash`, root
  `rumplestilzken/DeepSeek-V4.1-Flash-1017-abliterated`, 1,048,576 ctx;
- first request 0.43 s, exact `pack complete` completion; second request
  HTTP 200 (64/64 reasoning tokens, finish `length`).

Cost of one rail: the core distribution is slower (rank zero ~1250 s vs 746 s
with two rails) because one 100GbE flow per peer replaces round-robining over
both. Multi-rail serving is unqualified by the engine (upstream qualifies only
GLM-5.3 TP4 on four Sparks); re-enable with `ROCE_UVERBS_EXTRA` only as an
experiment, and keep `HIDE_FABRIC_B_DEV=0` in that case.

Operational notes learned the hard way:

- Remote `sudo` must be invoked with the password on stdin or via the
  Vaultwarden askpass; a Hermes sudo shim intercepts `sudo -A` and it silently
  does nothing. `drop_caches` is what releases the ~110 GiB a crashed run
  leaves behind (page cache the kernel stops counting as reclaimable);
- `sparkrun setup clear-cache` does exactly that and is the supported path;
- `hf-lane up` waits for `/health` with a short internal timeout and can report
  `rank zero did not become healthy` seconds before the port opens; the group
  keeps starting regardless — poll `/health` yourself.

## Node core cache (local verify instead of stream)

`AGENT_CACHE` must be the CONTAINER path `/home/flare/.cache/flare` — that is
where the host's `~/.cache/flare` is mounted. It was set to the host path,
which does not exist in the agent (HOME=/home/flare), so every received rank
core landed in the container's writable layer, died with the container, and
every `up` re-streamed 472 GiB per peer. With the mount path the core persists
under `~/.cache/flare/models`; the next launch reports the node as `(cached)`
and runs `Verify cached rank core` instead of `Receive rank core over CX7`.

Operational changes that came with it:

- `up` now waits up to `HEALTH_WAIT_SECONDS` (default 2400), prints progress
  every 30 s, and fails fast only when the group itself reports
  `exited with status`;
- `up` drops held page cache via `sparkrun setup clear-cache` when rank zero
  has under 85 GiB free (a stopped run leaves ~110 GiB unreclaimable until
  dropped);
- `down` resolves the live timestamped instance from `orbit ls`, stops it, and
  sweeps `--pid host` rank processes from inside the agent before removing it;
- `orbit run` progress goes to stderr; `up` captures both streams so the
  instance name in `up.log` always survives;
- agents start with `--restart no`: a host reboot leaves `hf-agent` down and only
  `hf-lane up` brings it back. Autostart had docker start a container at boot
  whose `/tmp/hf-infiniband` bind source was recreated empty — rank 0 then died
  at `no active RDMA device has a RoCEv2 IPv4 GID`, while `up` reused the
  container (label matched) and never re-made the symlink;
- the one-device sysfs view now lives at `~/.cache/flare/infiniband`
  (`SYSFS_MASK_DIR`), not `/tmp`, and `up` refreshes it on every node before the
  agent check: it is a live bind mount, so a reused container picks it up too.

## Warm verify: hash the rank's extents, not the whole container (12-05)

The rank core is ONE content-addressed payload (471.7 GiB `model.safetensors`);
the receiver refuses to slice it, and the old warm path hashed all of it every
launch (~626 MB/s, ~10 min of a ~12.9 min start). `hyperflare-lane:ranges` is the
same engine built from `~/flare-build/src` with the verified marker (v3)
recording a `payload_sha256` over the rank's signed payload slices:

- `VerifiedCore::rank_read_ranges()` (helios protection) resolves the rank's
  `PayloadUse` slices to merged byte extents per file;
- `verified_marker_matches` re-hashes only those extents
  (`sha256_ranges`), so a warm launch reads ~189.5 GiB per peer instead of
  471.7 GiB — measured `read_bytes` stops there;
- the stale/absent-marker path still runs the full `verify_stored_data_with_progress`
  once and then writes the v3 marker; the rcv path writes it after
  `staging.commit()` (publication seals files, changing their status time);
- `orbit/agent.rs` records a conservative whole-primary marker for the initial
  entry; the first rank launch re-derives the extents and rewrites it.

Measured on 12-05 (4×Spark, TP4, single rail):

| build | health gate | first chat completion |
|---|---|---|
| full-container hash | 757 s | — |
| ranges, cold marker (full verify once) | 267 s | — |
| ranges, warm marker | **205–212 s** | **331–341 s** |

`SERVE_IMAGE=hyperflare-lane:ranges` is built locally on each Spark from the
`hyperflare-lane:local` base plus the new `flare` binary (~32 MB layer), not via
`hf-lane build` (that clones and compiles from scratch).

## Unified-memory reserve (12-05)

`[memory] reserve = "16 GiB"` in `~/.config/flare/config.toml` did not change
observed headroom (spark1 sat at 6.9 GiB available — the same ~5% band where it
wedged twice). The engine's own per-GPU flag does work: `MEMORY_LIMIT=-16g` in
`conf/lane.env` is passed to every rank as `--memory-limit=-16GiB`. After load
all four Sparks report **15.2–16.0 GiB MemAvailable** instead of 6.9–7.9 GiB,
with the same start times. `KV_PAGES=100000` still caps the pool (~12.8M tokens);
it is the next lever if more headroom is ever needed.

## Head-node failures, node guards and the orch monitor (12-05)

spark1 (rank 0) went down four times on 12-05: 12:21 PM, 1:13 PM, 2:43 PM,
3:02 PM. What the evidence says:

- The last two happened with **15 GiB MemAvailable** (the 16 GiB reserve held),
  so memory pressure is ruled out for them.
- **Nothing was logged first**, on any of them: no NVRM/Xid, hung task, lockup,
  RCU stall, AER, thermal or OOM line; no pstore record; no BERT/GHES firmware
  error at the next boot. The SBSA watchdog did not cause the resets (no
  "System reset by WDT", CARDRESET boot status 0).
- Wedge 3: last journal write 2:43:27 PM, next kernel boot 2:44:36 PM — 69 s,
  shorter than the 60 s watchdog plus boot. The box **reset itself**; it did
  not hang.
- **spark1 runs hottest**: idle 53–56 °C against 40–49 °C on the peers, and it
  booted at 66–68 °C after wedge 3.

Leading hypotheses: heat or power at the head node under load. No software
guard can pre-empt an instantaneous reset. What the guard does is catch every
failure that warns, and record the last second of the ones that don't.

### hf-guard (every Spark)

`bin/hf-guard` runs in a privileged container `hf-guard` (`--pid host`,
`--network none`, `--restart no`), started by every `up` and by
`bin/hf-lane guard start`. `up` refuses to launch unless all four are armed
(`GUARD=0` overrides). Every second it writes one fsync'd sample to
`~/flare-runtime/guard/<host>.log` (memory, load, rank pid:state:RSS, all seven
ACPI zones, GPU temp/power/clock/util every 5 s, NV_ERR count) and follows the
kernel log into `<host>.kern.log`.

Trips, only while a rank runs (knobs in `conf/lane.env`):

| trip | condition |
|---|---|
| mem | MemAvailable ≤ `GUARD_FLOOR_GIB` (8) on 2 samples in a row |
| thermal | hottest ACPI zone ≥ `GUARD_TEMP_C` (95) on 3 samples |
| kernel | GPU Xid / fell off the bus, hung task, soft/hard lockup, RCU stall, BUG/Oops, mlx5 fatal, AER uncorrected, fatal hardware error, critical temperature, OOM kill |

On a trip it **dives out**: forensic snapshot to
`~/flare-runtime/guard/forensics/<UTC>-<reason>/` (meminfo before/after, ps,
the rank's status and kernel stack, `nvidia-smi -q`, kernel log, last samples),
marker `TRIPPED`, then SIGTERM to the rank on that node (SIGKILL after 10 s, 3 s
for memory). If the rank survives SIGKILL it is in the driver: the guard dumps
blocked tasks (sysrq w). **No container is stopped or removed**; the peers'
ranks exit when they lose this one, their agents stay up, and nothing
restarts. The guard acts once, then only samples until the next `up` re-arms
it (`up` archives the old marker under `forensics/acked-<UTC>/`).

Verified 12-05: `guard selftest` (sysrq help text as a harmless real kernel
line) was detected on all four and reached orch's event log within one poll.
A drill on spark1 (decoy process named like a rank, separate guard instance
with a 500 GiB floor) tripped in ~1 s, SIGTERMed the decoy (gone in < 0.5 s),
wrote the full forensic set, and left the decoy's container running.
Note: these hosts accept `/dev/kmsg` writes; through `on_node`, `sh -c '…'`
must be ONE quoted string, or ssh runs the redirect on the host.

### hf-monitor (orch)

`bin/hf-monitor`, started by every `up` or `bin/hf-lane monitor start`, keeps
the evidence off the Sparks in `~/flare-runtime/monitor/` on orch: live copies
of every node's guard samples and kernel log (they end where the node's
network did, not where its page cache was last flushed), `events.log` (local
12-hour time), `metrics.log` (KV pages, requests, tokens, per-node hottest
zone/GPU/MemAvailable every 30 s), and an `incidents/<UTC>-<kind>/` snapshot on
every failure. It mails once per failure (node down, /health down 30 s, guard
TRIP/KERNEL-ALERT) and once on recovery via `bin/hf-notify` (same SMTP path
as the spark hardware report; secret read from Vaultwarden at send time).
It restarts nothing.

Host-level layers from the 11-16 sglang lane remain in place on all four:
`vm.min_free_kbytes=1 GiB`, `vm.oom_kill_allocating_task=1`, earlyoom
(`-m 2`), and the SBSA hardware watchdog (systemd `RuntimeWatchdogSec=60s`).
