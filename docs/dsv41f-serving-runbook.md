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
- CX7: fabric A = `enp1s0f1np1`/`rocep1s0f1`/`uverbs1`/192.168.0.x is the **only
  usable** fabric; fabric B 192.168.1.x is active but unusable. Agents + prep are
  pinned to fabric A (`B12X_ROCE_HCA=rocep1s0f1`, only `--device uverbs1` mapped),
  so core distribution (which follows the RDMA rail devices) rides 192.168.0.x.
  Verified: peers' `enp1s0f1np1` RX ~500 GiB during load. (The serving rendezvous
  29800 is small coordination on rank0's tailscale IP — the bulk is CX7.)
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
4. **SERVE RoCE device = fabric A** (host change, NOT persistent). `flare run` has **no**
   HCA flag or env ("No environment-variable behavior switches"); it auto-selects the
   alphabetically-first ACTIVE CX7 device that supplies an IPv4 endpoint. Both fabrics are
   active, and `roceP2p1s0f1` (fabric B, 192.168.1.x, uppercase `P` sorts first) is the
   UNUSABLE one whose uverbs node isn't mapped → `RoCE transport setup failed: RDMA device
   roceP2p1s0f1 not found`. `B12X_ROCE_HCA` only pins **prep**, not serve. **Fix: strip
   fabric B's IPv4 on every node so only fabric A (rocep1s0f1) is a serving endpoint:**

       for n in spark1 spark2 spark3 spark4; do ssh $n "SUDO_ASKPASS=/dev/shm/.hbap \
         sudo -A ip addr flush dev enP2p1s0f1np1"; done   # reversible: re-add 192.168.1.13X/24

   Verify: `flare doctor` should read `1 of 2 active CX7 devices … rocep1s0f1 (enp1s0f1np1,
   192.168.0.13X)`. This does NOT survive reboot — reapply after any spark reboot, or make
   it persistent (netplan/udev) / fold into cmd_up. sudo on the sparks: `sudo -A` with a
   tmpfs askpass works; plain `-S` and mixing `-A`/`-S` are rejected.

## Current state (2026-12-04 ~20:05 UTC) — relaunch in progress with all fixes

- Core verified serving earlier tonight (`/v1/models` + exact `pack complete` completion).
- After applying fixes 1–4, relaunched `hf-lane up`: group `hf-lane-20261204T200255Z-547b`,
  **rendezvous 10.0.0.133:29800 (local, no tailscale)**, all ranks running, cold full-core
  distribution over CX7 (~20 min — each peer streams the full 471.7 GiB into page cache,
  not disk; MemFree drops but MemAvailable stays flat until the shard goes resident). The
  RoCE connect that previously failed should now pick fabric A. Verify with section 4 after
  the ~11 min warmup once distribution+load finish.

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
e5d0716 core_ref via cluster node · 8c255ea hf-lane monitor nvrm_count fix.
Host change (not a commit): strip fabric-B IPv4 on all 4 sparks so serve RoCE picks fabric A.
