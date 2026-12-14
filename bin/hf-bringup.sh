#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# One-shot bring-up of the four-Spark TP4 lane: checkpoint, images, pairing,
# core, agents, serving group, monitors, smoke bench.
#
#   bin/hf-bringup.sh check                 prerequisites only, nothing started
#   bin/hf-bringup.sh                       full run
#   bin/hf-bringup.sh --skip-download       checkpoint assumed cached
#   bin/hf-bringup.sh --force-prep          re-export the core even if present
#   bin/hf-bringup.sh --no-serve            everything up to and including agents
#   bin/hf-bringup.sh --validate            probe the checkpoint path, host and
#                                           container, download and build nothing
#   bin/hf-bringup.sh --dry-run             print every remote action, run none
#
# Every step is idempotent: cached artifacts are reused, running agents are left
# running, and an existing core is not rebuilt unless --force-prep is given.
# If the core is absent, it is downloaded from CORE_REPO before any export.
#
# Run on the controller host (orch). Requires conf/lane.env; set
# LANE_ENV=conf/lane.10m.env for the 10M lane.

set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
LANE_ENV=${LANE_ENV:-$ROOT/conf/lane.env}
export LANE_ENV
# shellcheck source=/dev/null
source "$LANE_ENV"

LANE=$ROOT/bin/hf-lane
STAMP=$(date +%Y%m%dT%H%M%S)
LOG=$RUN_DIR/bringup.$STAMP.log

SKIP_DOWNLOAD=0
FORCE_PREP=0
NO_SERVE=0
DRY=0
for arg in "$@"; do
    case $arg in
        check) CHECK_ONLY=1 ;;
        --skip-download) SKIP_DOWNLOAD=1 ;;
        --force-prep) FORCE_PREP=1 ;;
        --no-serve) NO_SERVE=1 ;;
        --validate) VALIDATE=1 ;;
        --dry-run) DRY=1 ;;
        -h|--help) sed -n '3,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

step() { printf '\n\033[1m==> %s\033[0m\n' "$*" | tee -a "$LOG"; }
info() { printf '    %s\n' "$*" | tee -a "$LOG"; }
die()  { printf '\033[31mfailed:\033[0m %s\n' "$*" | tee -a "$LOG" >&2; exit 1; }
run()  { if (( DRY )); then printf '    [dry] %s\n' "$*" | tee -a "$LOG"; else "$@" 2>&1 | tee -a "$LOG"; fi; }

remote() { # remote NODE CMD...
    local node=$1; shift
    if (( DRY )); then printf '    [dry] %s: %s\n' "$node" "$*" | tee -a "$LOG"
    else ssh -o BatchMode=yes -o ConnectTimeout=8 "$SSH_USER@$node" "$@" 2>&1 | tee -a "$LOG"; fi
}

mkdir -p "$RUN_DIR"
printf 'bringup %s from %s\n' "$STAMP" "$(hostname -s)" >"$LOG"

[[ $(hostname -s) == "$CONTROLLER_HOST" ]] || die "run on $CONTROLLER_HOST"

if [[ ${VALIDATE:-0} == 1 ]]; then
    step "validate only"
    # Nodes carry no checkout: the probe only reads the local filesystem, so it is
    # streamed to each node's python over stdin instead of being installed there.
    rc=0
    for node in "${NODES[@]}"; do
        printf '\n-- %s\n' "$node" | tee -a "$LOG"
        ssh -o BatchMode=yes -o ConnectTimeout=8 "$SSH_USER@$node" \
            "python3 - --hf-home $(printf %q "$HF_HOME") --repo $(printf %q "$MODEL_REPO") \
             --revision $(printf %q "$MODEL_REV") --where node" \
            <"$ROOT/tools/validate_model.py" 2>&1 | tee -a "$LOG" || rc=1
    done
    printf '\n-- controller\n' | tee -a "$LOG"
    "$LANE" validate-model | tee -a "$LOG" || rc=1
    exit $rc
fi

# ---------------------------------------------------------------- 1. preflight

step "preflight"
run "$LANE" check || die "preflight failed; fix the node above before continuing"
if [[ ${CHECK_ONLY:-0} == 1 ]]; then
    step "check only"
    info "preflight clean; nothing started"
    exit 0
fi

# ---------------------------------------------------------------- 2. checkpoint

REPO=rumplestilzken/DeepSeek-V4.1-Flash-1017-abliterated
REV=3e7ce9e71142ee821de23c87e72f97f34c374bd8
SNAP_PATTERN="models--rumplestilzken--DeepSeek-V4.1-Flash-1017-abliterated/snapshots/$REV"

step "checkpoint"
for node in "${NODES[@]}"; do
    have=$(remote "$node" "ls $HF_HOME/hub/$SNAP_PATTERN/model.safetensors.index.json" 2>/dev/null | tail -1 || true)
    if [[ -n $have && $SKIP_DOWNLOAD == 0 ]]; then
        info "$node: cached"
        continue
    fi
    [[ $SKIP_DOWNLOAD == 1 ]] && die "$node: checkpoint missing and --skip-download was given"
    avail=$(ssh -o BatchMode=yes "$SSH_USER@$node" "df -Pm $HF_HOME | awk 'NR==2{print \$4}'")
    (( avail >= 520000 )) || die "$node: ${avail}M free under $HF_HOME, 520000M needed; free disk first"
    info "$node: pulling $REPO@${REV:0:8} (4 workers)"
    # Prefer the fleet's own downloader: it caps workers so earlyoom does not
    # kill a serving scheduler, and it preflights remaining bytes.
    remote "$node" "if [ -x \$HOME/bin/hf-download.sh ]; then \
            \$HOME/bin/hf-download.sh $REPO --max-workers 4; \
        else \
            docker run --rm -v $HF_HOME:$HF_HOME -e HF_HOME=$HF_HOME $PREPARE_IMAGE \
                /work/.venv/bin/hf download $REPO --revision $REV --max-workers 4; \
        fi"
    remote "$node" "ls $HF_HOME/hub/$SNAP_PATTERN/model.safetensors.index.json" >/dev/null \
        || die "$node: pull finished without an index; inspect before retrying"
done

# ---------------------------------------------------------------- 3. images

step "images"
missing=0
for node in "${NODES[@]}"; do
    remote "$node" "docker image inspect $SERVE_IMAGE $PREPARE_IMAGE" >/dev/null 2>&1 || missing=1
done
if (( missing )); then
    info "building on ${NODES[0]} and shipping to peers"
    run "$LANE" build || die "image build failed"
else
    info "images present on all ${#NODES[@]} nodes"
fi

# ---------------------------------------------------------------- 4. pairing

step "pairing"
if [[ -f $HOME/.config/flare/orbit.sparks.toml ]] && [[ -f $HOME/.config/flare/orbit/controller.key ]]; then
    info "controller key and cluster list present"
else
    run "$LANE" pair || die "pairing failed"
fi

# ---------------------------------------------------------------- 5. core

step "core"
# The core lives on rank zero; the controller is not required to have one.
# It is a file for the 10M pack (a directory for older exported cores), so test
# for existence rather than type. If absent, fetch the published core before
# falling back to the long export. --force-prep deliberately rebuilds.
if (( FORCE_PREP )); then
    info "exporting TP4 core, chunk ${CHUNK:-8192}, concurrency $MAX_CONCURRENCY — this is the long step"
    run "$LANE" prep --ranks 4 || die "export failed; see $RUN_DIR/join.*.log"
elif ssh -o BatchMode=yes "$SSH_USER@${NODES[0]}" "test -e $(printf %q "$CORE")" 2>/dev/null; then
    info "core present on ${NODES[0]} at $CORE (--force-prep to rebuild)"
elif [[ -n ${CORE_REPO:-} ]]; then
    info "core missing on ${NODES[0]}; fetching published core from $CORE_REPO"
    run "$LANE" ensure-core || die "core download failed; rerun with --force-prep to rebuild"
else
    info "core missing on ${NODES[0]} and CORE_REPO is unset; exporting TP4 core, chunk ${CHUNK:-8192}, concurrency $MAX_CONCURRENCY — this is the long step"
    run "$LANE" prep --ranks 4 || die "export failed; see $RUN_DIR/join.*.log"
fi

# ---------------------------------------------------------------- 6. agents + group

step "agents"
run "$LANE" up --dry-run || die "placement refused"
(( NO_SERVE )) && { info "--no-serve: agents only"; run "$LANE" status; exit 0; }
run "$LANE" up || die "serve group failed; bin/hf-lane logs ${NODES[0]}"

# ---------------------------------------------------------------- 7. monitors

step "monitors"
if pgrep -f "[h]f-teardown|[h]f-lane monitor" >/dev/null; then
    info "a monitor is already running"
else
    setsid nohup "$LANE" monitor >"$RUN_DIR/monitor.$STAMP.log" 2>&1 &
    echo $! >"$RUN_DIR/monitor.pid"
    info "lane monitor -> $RUN_DIR/monitor.$STAMP.log (pid $(cat "$RUN_DIR/monitor.pid"))"
fi

# Per-node resource sampler: 10 s rows, CSV, cheap enough to leave on.
SAMPLER=$RUN_DIR/sampler.$STAMP.log
for node in "${NODES[@]}"; do
    setsid nohup ssh -o BatchMode=yes "$SSH_USER@$node" \
        "while :; do printf '%s,%s,%s,%s\n' \"\$(date +%s)\" \"\$(awk '/MemAvailable/{printf \"%d\", \$2}' /proc/meminfo)\" \"\$(nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu --format=csv,noheader | tr ',' ' ')\" \"\$(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)\"; sleep 10; done" \
        >>"$SAMPLER" 2>&1 &
    echo $! >>"$RUN_DIR/sampler.pids"
done
info "resource sampler -> $SAMPLER"

# ---------------------------------------------------------------- 8. smoke

step "smoke"
run "$LANE" bench --mode single --prompt-tokens 2048 --max-tokens 32 --out "$RUN_DIR/smoke.$STAMP.json" \
    || die "lane answered /health but not a request"

step "ready"
curl -fsS "http://${NODES[0]}:$HTTP_PORT/v1/models" | tee -a "$LOG" || true
cat <<EOF | tee -a "$LOG"

lane up. endpoints on ${NODES[0]}:$HTTP_PORT
  bench:   bin/hf-lane bench --mode ladder --to 65536
  watch:   tail -f $RUN_DIR/monitor.$STAMP.log
  stop:    bin/hf-teardown.sh
EOF