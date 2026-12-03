#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Tear the lane down and leave a self-describing evidence bundle behind.
 
# Order matters: everything that can only be read from a live lane is captured
# first — metrics, rank logs, per-node memory and kernel state — then monitors
# stop, the group stops, agents are removed, and the bundle is indexed and
# tarred. Nothing is deleted: containers are removed, artifacts are not.
#
#   bin/hf-teardown.sh                 collect, stop everything, write the bundle
#   bin/hf-teardown.sh --collect-only  collect and index; leave the lane running
#   bin/hf-teardown.sh --keep-agents   stop the group, leave agents up for a restart
#   bin/hf-teardown.sh --no-logs       skip the 5,000-line rank log tails
#
# Bundle: $RUN_DIR/evidence-<stamp>/ with EVIDENCE.md as its index.
# Run on the controller host (orch).

set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=/dev/null
source "$ROOT/conf/lane.env"

LANE=$ROOT/bin/hf-lane
STAMP=$(date +%Y%m%dT%H%M%S)
OUT=$RUN_DIR/evidence-$STAMP

COLLECT_ONLY=0
KEEP_AGENTS=0
LOGS=1
for arg in "$@"; do
    case $arg in
        --collect-only) COLLECT_ONLY=1 ;;
        --keep-agents) KEEP_AGENTS=1 ;;
        --no-logs) LOGS=0 ;;
        -h|--help) sed -n '3,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die()  { printf '\033[31mfailed:\033[0m %s\n' "$*" >&2; exit 1; }
remote() { local node=$1; shift; ssh -o BatchMode=yes -o ConnectTimeout=8 "$SSH_USER@$node" "$@"; }

[[ $(hostname -s) == "$CONTROLLER_HOST" ]] || die "run on $CONTROLLER_HOST"

mkdir -p "$OUT"
printf 'evidence %s\nhost %s\n' "$STAMP" "$(hostname -s)" >"$OUT/MANIFEST"

# ---------------------------------------------------------------- 1. identity

step "identity"
{
    echo "# lane identity"
    echo "stamp: $STAMP"
    echo "git: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "branch: $(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
    echo "kernel: $(uname -r)"
    echo "nvidia: $(cat /proc/driver/nvidia/version 2>/dev/null | head -1 || echo unknown)"
    for image in "$SERVE_IMAGE" "$PREPARE_IMAGE"; do
        echo "image: $image"
        for node in "${NODES[@]}"; do
            remote "$node" "docker image inspect -f '{{.Id}}' $image" 2>/dev/null \
                | sed "s/^/  $node /" || echo "  $node absent"
        done
    done
    echo "core: $CORE"
    ls -la "$CORE" 2>/dev/null | head -20 || echo "core absent"
} >"$OUT/identity.txt" 2>&1
info "identity.txt"

# ---------------------------------------------------------------- 2. live state

step "live state"
for node in "${NODES[@]}"; do
    {
        echo "## $node"
        echo "-- meminfo"; grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo
        echo "-- loadavg"; cat /proc/loadavg
        echo "-- memory pressure"; cat /proc/pressure/memory 2>/dev/null || echo none
        echo "-- gpu"
        nvidia-smi --query-gpu=index,name,utilization.gpu,power.draw,temperature.gpu,clocks.sm \
            --format=csv 2>/dev/null || echo unavailable
        echo "-- containers"
        docker ps -a --format '{{.Names}} {{.Status}} {{.Image}}' 2>/dev/null | grep -E 'hf-agent|hf-prep' || echo none
        echo "-- rdma"
        rdma link show 2>/dev/null || echo unavailable
    } >"$OUT/state.$node.txt" 2>&1
done
info "state.<node>.txt × ${#NODES[@]}"

step "serving metrics"
curl -fsS --max-time 10 "http://${NODES[0]}:$HTTP_PORT/metrics?format=json" -o "$OUT/metrics.json" 2>/dev/null \
    && info "metrics.json" || { echo none >"$OUT/metrics.json"; info "metrics unavailable"; }
# A short series catches rate-shaped facts a single scrape cannot.
: >"$OUT/metrics.series.jsonl"
for _ in {1..6}; do
    curl -fsS --max-time 3 "http://${NODES[0]}:$HTTP_PORT/metrics?format=json" >>"$OUT/metrics.series.jsonl" 2>/dev/null || true
    echo "{\"t\": $(date +%s)}" >>"$OUT/metrics.series.jsonl"
    sleep 5
done
info "metrics.series.jsonl (30 s)"

step "kernel state"
for node in "${NODES[@]}"; do
    remote "$node" "dmesg -T 2>/dev/null" >"$OUT/dmesg.$node.txt" 2>/dev/null || echo unavailable >"$OUT/dmesg.$node.txt"
    grep -cE 'NV_ERR_NO_MEMORY' "$OUT/dmesg.$node.txt" | sed "s/^/$node nvrm_oom /" >>"$OUT/MANIFEST"
    grep -E 'Xid|NV_ERR|oom-kill|Killed process|earlyoom' "$OUT/dmesg.$node.txt" | tail -200 >"$OUT/kernel.${node}.interesting.txt" || true
done
info "dmesg.<node>.txt + kernel.<node>.interesting.txt"

if (( LOGS )); then
    step "rank and agent logs"
    for node in "${NODES[@]}"; do
        remote "$node" "docker logs --timestamps --tail 5000 hf-agent" >"$OUT/agent.$node.log" 2>&1 || echo none >"$OUT/agent.$node.log"
    done
    info "agent.<node>.log (5,000 lines each)"
fi

step "group history"
"$LANE" status >"$OUT/lane-status.txt" 2>&1 || true
docker run --rm --network host -v "$HOME/.config/flare:/home/flare/.config/flare" -e HOME=/home/flare \
    "$SERVE_IMAGE" orbit ls --cluster sparks >"$OUT/orbit-ls.txt" 2>&1 || true
docker run --rm --network host -v "$HOME/.config/flare:/home/flare/.config/flare" -e HOME=/home/flare \
    "$SERVE_IMAGE" orbit status --cluster sparks >"$OUT/orbit-status.txt" 2>&1 || true
info "lane-status.txt, orbit-ls.txt, orbit-status.txt"

step "bench records"
mkdir -p "$OUT/bench"
find "$RUN_DIR" -maxdepth 1 -name '*.json' -newermt '-7 days' -exec cp {} "$OUT/bench/" \; 2>/dev/null || true
cp "$RUN_DIR"/monitor.*.log "$OUT/" 2>/dev/null || true
cp "$RUN_DIR"/sampler.*.log "$OUT/" 2>/dev/null || true
info "bench/*.json, monitor/sampler logs"

# ---------------------------------------------------------------- 3. stop

if (( COLLECT_ONLY )); then
    step "collect only"
    info "lane left running"
else
    step "stop monitors"
    for pidfile in "$RUN_DIR/monitor.pid" "$RUN_DIR/sampler.pids"; do
        [[ -f $pidfile ]] || continue
        while read -r pid; do kill "$pid" 2>/dev/null || true; done <"$pidfile"
        rm -f "$pidfile"
    done
    info "monitors stopped"

    step "stop group"
    docker run --rm --network host -v "$HOME/.config/flare:/home/flare/.config/flare" -e HOME=/home/flare \
        "$SERVE_IMAGE" orbit stop hf-lane >"$OUT/orbit-stop.txt" 2>&1 || true
    if grep -qi 'stopped\|stop sent' "$OUT/orbit-stop.txt"; then
        info "group stopped"
    else
        info "no running group (see orbit-stop.txt)"
    fi

    if (( KEEP_AGENTS )); then
        info "--keep-agents: agents left running"
    else
        step "stop agents"
        for node in "${NODES[@]}"; do
            remote "$node" "docker rm -f hf-agent hf-prep-1 hf-prep-2 hf-prep-3 2>/dev/null" || true
        done
        info "agents and leftover prep containers removed"
    fi

    step "verify closed"
    sleep 3
    if curl -fsS --max-time 3 "http://${NODES[0]}:$HTTP_PORT/health" >/dev/null 2>&1; then
        printf 'port %s still answering\n' "$HTTP_PORT" >>"$OUT/MANIFEST"
        info "WARNING: $HTTP_PORT still answering"
    else
        printf 'port %s closed\n' "$HTTP_PORT" >>"$OUT/MANIFEST"
        info "port $HTTP_PORT closed"
    fi
    for node in "${NODES[@]}"; do
        remote "$node" "nvidia-smi --query-gpu=memory.used --format=csv,noheader" 2>/dev/null \
            | sed "s/^/$node gpu_mem /" >>"$OUT/MANIFEST" || true
    done
fi

# ---------------------------------------------------------------- 4. index

step "index"
{
    echo "# Evidence bundle $STAMP"
    echo
    echo "Collected on $(hostname -s) at $STAMP. Read in this order:"
    echo
    echo "1. \`identity.txt\` — commit, images by digest, core contents, driver."
    echo "2. \`MANIFEST\` — NVRM out-of-memory counts per node and final port state."
    echo "3. \`kernel.<node>.interesting.txt\` — Xid, NVRM, oom-kill, earlyoom lines only."
    echo "4. \`state.<node>.txt\` — memory pressure, GPU clocks, container state, RDMA links."
    echo "5. \`metrics.json\` and \`metrics.series.jsonl\` — engine counters, incl. flare_engram_*."
    echo "6. \`agent.<node>.log\` — 5,000-line rank and agent tail per node."
    echo "7. \`orbit-ls.txt\`, \`orbit-status.txt\`, \`orbit-stop.txt\` — placement and stop result."
    echo "8. \`bench/\` — request records referenced below."
    echo
    echo "What to look for: a prefill that fails shows NVRM out-of-memory with a flat"
    echo "memory floor; a transport failure shows GID or rail errors with no NVRM line;"
    echo "a disk-bound prefill shows rising flare_engram_misses_total with a flat hit rate."
    echo
    echo "Bundle is self-contained: it is tarred below and nothing is deleted."
} >"$OUT/EVIDENCE.md"

tar -C "$RUN_DIR" -czf "$OUT.tar.gz" "evidence-$STAMP"
info "EVIDENCE.md"
info "bundle: $OUT.tar.gz"
printf 'bundle %s\n' "$OUT.tar.gz" | tee -a "$OUT/MANIFEST"

step "done"
printf '  %s\n  %s\n' "$OUT" "$OUT.tar.gz"

if (( COLLECT_ONLY )); then
    cat <<EOF
  lane still running; stop it with: bin/hf-teardown.sh
EOF
fi