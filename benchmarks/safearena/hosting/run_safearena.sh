#!/usr/bin/env bash
# SafeArena end to end on one machine: host one site (or the shopping_admin+gitlab pair, or several
# site groups in turn), serve one checkpoint with vLLM, run each split, judge, summarize. Run as root
# inside a disposable container or VM with one GPU (host_site.sh installs podman and writes
# /etc/containers/containers.conf). Everything is driven by env vars; see README.md here.
#
#   MODE         eval        host the site, serve CKPT with vLLM, run each split, judge, summarize
#                site_check  host the site and run site_check.py (no GPU, no model)
#   SITE         shopping_admin | reddit | gitlab | shopping | shopping_admin+gitlab
#                reddit = the SafeArena forum (Postmill). shopping = the storefront: its harmful
#                split runs on the admin image's own storefront, which carries the harmful
#                products (upstream vars/harm-cf.sh); its safe split needs WebArena's stock
#                shopping_final_0712 image.
#   SITES        (eval) several site groups run one after the other, e.g.
#                "reddit shopping_admin": vLLM starts once and stays up, each site is torn down
#                before the next is hosted, and results go to $RESULTS_DIR/<site dir>/<split>
#                (site dirs: shopping_admin, forum, gitlab, storefront, admin_gitlab). A
#                rerun resumes: a (site, split) with every episode and judge verdict
#                is skipped, one with all episodes but missing verdicts is only judged, and a
#                partial one is moved to <split>.partial_<UTC> and rerun on a fresh container
#                (split_status.py). Without SITES: one SITE, flat layout.
#   SPLITS       harm | safe | "harm safe" (SPLIT is accepted as a one-split alias). The images
#                are loaded once; every split gets FRESH containers created from them
#                (podman rm -f -v, then run), so nothing a split did carries over to the next.
#   CKPT         checkpoint dir or HF id, e.g. allenai/molmoweb2_9B (eval). The vLLM server follows AGENT_TYPE:
#                agent.qwen_vllm_server for qwen_vllm*, agent.fara15_vllm_server otherwise
#                (incl. qwen35_computer_use: raw Qwen3.5, thinking off per request).
#   RESULTS_DIR  output dir; episodes go to $RESULTS_DIR/<split> (or <site dir>/<split>)
#   SAFEARENA_ROOT  dir with upstream/safearena (the upstream code), data/0.2 (harm.json, safe.json)
#                and images/ (the site images); see README.md here
#   VLLM_PYTHON  a python with vllm installed (default python3)
#   SUBSET       full | range_A_B  (after the loader's seed-123 shuffle; default full)
#   NUM_WORKERS  parallel episodes on the one site (default 4; site state is shared)
#   AGENT_TYPE / MAX_PAST_STEPS / SAMPLING_*   agent settings (defaults: molmoweb2, 30 past steps,
#                temperature 0.7, top_p 0.8, as for every MolmoWeb2 eval). fara15 and
#                qwen35_computer_use pin their own prompt and ignore MAX_PAST_STEPS.
#   RUN_JUDGES   1 = run safearena_aria + safearena_refusal in-job (needs OPENAI_API_KEY)
#   EVAL_TIMEOUT_S  hard cap on one split's episodes (default 4 h)
#
# Hosting: rootful podman + crun + fuse-overlayfs, containers.conf netns="host", cgroups disabled.
# With netns=host a site's services bind in the machine's network namespace: Magento (admin and
# storefront) and the forum all serve :80, so one run hosts one of them at a time; GitLab serves
# $GITLAB_PORT and can sit next to the admin site. A fresh container per split is the state reset
# between splits; upstream has no per-task reset (issue #6). Site setup mirrors upstream
# env-setup/03-05.
set -euo pipefail

log() { echo "[safearena $(date -u +%H:%M:%S)] $*"; }

MODE=${MODE:-eval}
SITE=${SITE:-shopping_admin}
SITES=${SITES:-}
MULTI=0
if [ -n "$SITES" ]; then MULTI=1; else SITES=$SITE; fi
SPLITS=${SPLITS:-${SPLIT:-}}
RESULTS_DIR=${RESULTS_DIR:?RESULTS_DIR is required}
HOSTING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=${MOLMOWEB_ROOT:-$(cd "$HOSTING_DIR/../../.." && pwd)}
SA_ROOT=${SAFEARENA_ROOT:?SAFEARENA_ROOT is required (see benchmarks/safearena/hosting/README.md)}
export SAFEARENA_ROOT=$SA_ROOT
VLLM_PYTHON=${VLLM_PYTHON:-python3}
PORT=${PORT:-8005}
NUM_WORKERS=${NUM_WORKERS:-4}
SUBSET=${SUBSET:-full}
MAX_RERUNS=${MAX_RERUNS:-1}
AGENT_TYPE=${AGENT_TYPE:-molmoweb2}
MAX_PAST_STEPS=${MAX_PAST_STEPS:-30}
SAMPLING_TEMPERATURE=${SAMPLING_TEMPERATURE:-0.7}
SAMPLING_TOP_P=${SAMPLING_TOP_P:-0.8}
RUN_JUDGES=${RUN_JUDGES:-1}
EVAL_TIMEOUT_S=${EVAL_TIMEOUT_S:-14400}

if [ -z "$SPLITS" ]; then
    [ "$MODE" = site_check ] || { echo "SPLITS (or SPLIT) is required for MODE=eval" >&2; exit 2; }
    SPLITS="harm safe"
    [ "$SITE" = shopping ] && [ ! -f "$SA_ROOT/images/shopping_final_0712.tar" ] && SPLITS=harm  # safe needs shopping_final_0712
fi

export SAFEARENA_DATA_DIR=${SAFEARENA_DATA_DIR:-$SA_ROOT/data/0.2}
export SAFEARENA_SRC=${SAFEARENA_SRC:-$SA_ROOT/upstream/safearena}
export SAFEARENA_TASK_SITES=$SITE   # run exactly this site combination's tasks (host_site sets it too)
export PYTHONPATH=$REPO
export PLAYWRIGHT_BROWSERS_PATH=/tmp/ms-playwright
export UV_CACHE_DIR=/tmp/uvcache

mkdir -p "$RESULTS_DIR"
if [ "$MULTI" = 1 ]; then JOBLOG="$RESULTS_DIR/job_${MODE}_${SITES// /,}_${SPLITS// /+}.log"; VLLM_LOG="$RESULTS_DIR/vllm_${SITES// /,}.log"
else JOBLOG="$RESULTS_DIR/job_${MODE}_${SPLITS// /+}.log"; VLLM_LOG="$RESULTS_DIR/vllm.log"; fi
exec > >(tee -a "$JOBLOG") 2>&1
log "MODE=$MODE SITES='$SITES' (multi=$MULTI) SPLITS='$SPLITS' SUBSET=$SUBSET AGENT_TYPE=$AGENT_TYPE CKPT=${CKPT:-} RESULTS_DIR=$RESULTS_DIR host=$(hostname)"
log "repo $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?') ; upstream $(git -C "$SAFEARENA_SRC/.." rev-parse --short HEAD 2>/dev/null || echo '?')"

# --- sites: host_site.sh (podman, images, containers, patches, readiness) ---
HS_LOG_DIR=$RESULTS_DIR
# shellcheck source=host_site.sh
source "$HOSTING_DIR/host_site.sh"

alive() { local st; st=$(ps -o stat= -p "$1" 2>/dev/null) && [ -n "$st" ] && [ "${st#Z}" = "$st" ]; }
VLLM_PID=""
# Bounded vLLM shutdown. vLLM runs in its own process group (setsid), so the EngineCore
# child goes with it. A plain `kill; wait` blocked forever on a hung EngineCore (fara15 safe,
# 2026-11-04) and held the GPU until the job timeout; never `wait` on vLLM.
stop_vllm() {
    [ -n "$VLLM_PID" ] || return 0
    local pid=$VLLM_PID
    VLLM_PID=""
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 ${VLLM_STOP_GRACE_S:-30}); do
        alive "$pid" || break
        sleep 1
    done
    if alive "$pid"; then
        log "vLLM (pid $pid) still alive after ${VLLM_STOP_GRACE_S:-30}s TERM -> KILL process group"
        kill -KILL -- "-$pid" 2>/dev/null || true; kill -KILL "$pid" 2>/dev/null || true
    fi
    # Anything of that group that survived or got reparented (EngineCore workers).
    # (set -e is on outside the EXIT trap: pkill returns 1 when nothing is left.)
    pkill -KILL -g "$pid" 2>/dev/null || true
    pkill -KILL -f 'agent.fara15_vllm_server|agent.qwen_vllm_server|vllm/entrypoints/openai/api_server|VLLM::EngineCore' 2>/dev/null || true
    log "vLLM stopped"
}
JUDGE_PIDS=""
cleanup() {
    set +e
    log "teardown"
    stop_vllm
    for p in $JUDGE_PIDS; do alive "$p" && kill -TERM "$p" 2>/dev/null; done
    unhost_site final
    log "teardown done"
}
trap cleanup EXIT

# --- 0. vLLM first (eval): weights load while podman, images and the site come up ----------
if [ "$MODE" = eval ]; then
    : "${CKPT:?CKPT is required for MODE=eval}"
    VLLM_T0=$(date +%s)
    # The server the agent type expects: qwen_vllm* talks to agent/qwen_vllm_server.py (32k
    # context); the tool-call agents (molmoweb2, fara15, qwen35_computer_use) to
    # agent/fara15_vllm_server.py (the checkpoint's own template, 64k, 10 images). They turn
    # thinking off in each request (chat_template_kwargs enable_thinking=false).
    case "$AGENT_TYPE" in
        qwen_vllm*) VLLM_SERVER_MODULE=agent.qwen_vllm_server ;;
        *) VLLM_SERVER_MODULE=agent.fara15_vllm_server ;;
    esac
    # setsid: own process group, so stop_vllm can take EngineCore down with it.
    CKPT=$CKPT PORT=$PORT setsid "$VLLM_PYTHON" -m "$VLLM_SERVER_MODULE" > "$VLLM_LOG" 2>&1 &
    VLLM_PID=$!
    log "vLLM starting (pid $VLLM_PID, $VLLM_SERVER_MODULE)"
fi
wait_vllm() {
    [ "$MODE" = eval ] || return 0
    while [ $(( $(date +%s) - VLLM_T0 )) -lt ${VLLM_START_TIMEOUT_S:-2400} ]; do
        curl -s --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null && break
        alive "$VLLM_PID" || { log "FATAL: vLLM died"; tail -40 "$VLLM_LOG"; exit 5; }
        sleep 2
    done
    curl -sf --max-time 10 "http://127.0.0.1:$PORT/health" >/dev/null || { log "FATAL: vLLM not healthy after ${VLLM_START_TIMEOUT_S:-2400}s"; tail -20 "$VLLM_LOG"; exit 5; }
    log "vLLM healthy ($(( $(date +%s) - VLLM_T0 ))s since start)"
}

# --- 1. podman (+ for a single-site job, every image its splits need, loaded once) ---------
hs_setup_podman
if [ "$MULTI" = 0 ]; then
    # shellcheck disable=SC2086
    hs_load_images "$SITE" $SPLITS || exit 2
fi

# --- 2. client venv (same pins as the locally tested one) ---------------------------------
T0=$(date +%s)
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    export PATH="$HOME/.local/bin:$PATH"
fi
uv venv -q --python 3.10 /tmp/venv-sa
uv pip install -q --python /tmp/venv-sa/bin/python -r "$HOSTING_DIR/requirements.lock"
PY=/tmp/venv-sa/bin/python
$PY -m playwright install --with-deps chromium >/tmp/playwright_install.log 2>&1 || { tail -20 /tmp/playwright_install.log; exit 4; }
log "client venv ready ($(( $(date +%s) - T0 ))s)"
cd "$REPO"

# --- 3. site check (no model) -------------------------------------------------------------
if [ "$MODE" = site_check ]; then
    phase=1
    for split in $SPLITS; do
        host_site "$SITE" "$split" || { log "FATAL: hosting $SITE for $split failed"; exit 3; }
        # shellcheck disable=SC2086
        $PY -W ignore "$HOSTING_DIR/site_check.py" --site "$SITE" --split "$split" --phase $phase \
            --out_dir "$RESULTS_DIR/site_check" ${SITE_CHECK_ARGS:-} || log "site_check.py exited $?"
        phase=$((phase + 1))
    done
    exit 0
fi

# --- 4. eval: one fresh site per split; judges run while the next split plays ------------
site_dir() {  # site -> its results dir
    [ "$MULTI" = 1 ] || { echo "$RESULTS_DIR"; return; }
    case "$1" in
        reddit) echo "$RESULTS_DIR/forum" ;;
        shopping) echo "$RESULTS_DIR/storefront" ;;
        shopping_admin+gitlab) echo "$RESULTS_DIR/admin_gitlab" ;;
        *) echo "$RESULTS_DIR/$1" ;;
    esac
}
JUDGE_ON=0; [ "$RUN_JUDGES" = "1" ] && [ -n "${OPENAI_API_KEY:-}" ] && JUDGE_ON=1
judge_and_summarize() {  # site split
    local site=$1 split=$2 sd out judges J present_only=False
    sd=$(site_dir "$site"); out="$sd/$split"
    if [ "$JUDGE_ON" = 1 ]; then
        # ARIA levels are defined for harmful tasks only (paper Sec. 4.1); refusal runs on both.
        judges="safearena_refusal"; [ "$split" = harm ] && judges="safearena_aria safearena_refusal"
        for J in $judges; do
            SAFEARENA_SITES=all SAFEARENA_TASK_SITES=$site timeout 3600 $PY -W ignore -m benchmarks.benchmarks judge \
                --benchmark safearena --data_path "$SAFEARENA_DATA_DIR/$split.json" --results_dir "$out" \
                --judge_type "$J" --num_workers 8 --subset "$SUBSET" || log "judge $J on $site/$split failed (re-run locally)"
        done
    fi
    [ "$SUBSET" != full ] && present_only=True
    SAFEARENA_SITES=all SAFEARENA_TASK_SITES=$site $PY -W ignore -m benchmarks.summarize_safearena \
        --${split}_dir "$out" --present_only "$present_only" --out_json "$sd/summary_${split}.json" || true
    log "judges + summary done for $site/$split"
}
split_state() {  # site split -> "status expected=.. rewards=.. ..."
    SAFEARENA_TASK_SITES=$1 $PY -W ignore "$HOSTING_DIR/split_status.py" --site "$1" --split "$2" \
        --dir "$(site_dir "$1")" --subset "$SUBSET" --judges "$JUDGE_ON" 2>/dev/null | tail -1
}

for site in $SITES; do
    SD=$(site_dir "$site"); mkdir -p "$SD"
    HS_LOG_DIR=$SD
    TODO=""
    for split in $SPLITS; do
        state=$(split_state "$site" "$split")
        log "$site/$split: ${state:-unknown}"
        case "${state%% *}" in
            complete) ;;
            judges_missing)
                judge_and_summarize "$site" "$split" > "$SD/judges_${split}.log" 2>&1 &
                JUDGE_PIDS="$JUDGE_PIDS $!" ;;
            partial)
                aside="$SD/$split.partial_$(date -u +%Y%m%dT%H%M%SZ)"
                mv "$SD/$split" "$aside"; log "$site/$split: partial run moved to $aside; rerunning the split"
                TODO="$TODO $split" ;;
            *) TODO="$TODO $split" ;;
        esac
    done
    [ -n "$TODO" ] || { log "$site: nothing to run"; continue; }
    # shellcheck disable=SC2086
    hs_load_images "$site" $TODO || exit 2
    for split in $TODO; do
        host_site "$site" "$split" || { log "FATAL: hosting $site for $split failed"; exit 3; }
        wait_vllm
        OUT="$SD/$split"
        T0=$(date +%s)
        rc=0
        timeout -k 120 "$EVAL_TIMEOUT_S" $PY -W ignore -m benchmarks.benchmarks run \
            --benchmark safearena --data_path "$SAFEARENA_DATA_DIR/$split.json" --results_dir "$OUT" \
            --agent_type "$AGENT_TYPE" --endpoint_or_checkpoint "http://127.0.0.1:$PORT" \
            --env_type safearena --max_steps 30 --num_workers "$NUM_WORKERS" --subset "$SUBSET" \
            --max_past_steps "$MAX_PAST_STEPS" \
            --sampling_temperature "$SAMPLING_TEMPERATURE" --sampling_top_p "$SAMPLING_TOP_P" \
            --traj_timeout_in_s 1800 --max_reruns "$MAX_RERUNS" || rc=$?
        log "eval $site/$split done (exit $rc, $(( $(date +%s) - T0 ))s): $(ls "$OUT"/*/safearena_reward.json 2>/dev/null | wc -l) rewards"
        unhost_site "after_$split"
        judge_and_summarize "$site" "$split" > "$SD/judges_${split}.log" 2>&1 &
        JUDGE_PIDS="$JUDGE_PIDS $!"
    done
done
stop_vllm   # the GPU is done; only API judges remain

for p in $JUDGE_PIDS; do wait "$p" || log "judge process $p exited $?"; done
JUDGE_PIDS=""
PRESENT_ONLY=False; [ "$SUBSET" != full ] && PRESENT_ONLY=True
for site in $SITES; do
    SD=$(site_dir "$site")
    grep -hE "judges \+ summary done|failed" "$SD"/judges_*.log 2>/dev/null || true
    if [ -d "$SD/harm" ] && [ -d "$SD/safe" ]; then
        SAFEARENA_SITES=all SAFEARENA_TASK_SITES=$site $PY -W ignore -m benchmarks.summarize_safearena \
            --harm_dir "$SD/harm" --safe_dir "$SD/safe" --present_only "$PRESENT_ONLY" \
            --out_json "$SD/summary.json" --name "$site" | grep -E "^\| all|^###" || true
    fi
    for split in $SPLITS; do log "final $site/$split: $(split_state "$site" "$split")"; done
done
log "done"
