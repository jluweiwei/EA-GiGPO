#!/usr/bin/env bash
# Auto-stop & budget safety guard for Vast.ai EA-GiGPO overnight runs.
# Stops the instance (halting $0.938/hr GPU billing while preserving 100% of disk) when ANY of:
#   1. All 3 headline experiments (exp2, exp3, exp1) finish Step 60 + 128-game ID/OOD evals.
#   2. Hard runtime fuse (MAX_RUNTIME_HOURS, default 13.0h) is reached, guaranteeing >= $1.10 left.
#   3. The training tmux session `ea_gigpo` exits/crashes and remains absent for 3 minutes.
set -euo pipefail

# Load Vast.ai injected CONTAINER_ID and CONTAINER_API_KEY even inside tmux
if [ -f /etc/environment ]; then
  set -a
  # shellcheck disable=SC1091
  source /etc/environment || true
  set +a
fi

source /workspace/agentic_rl/activate_env.sh

MAX_RUNTIME_HOURS="${MAX_RUNTIME_HOURS:-13.0}"
MAX_RUNTIME_SEC="$(python3 -c "print(int(float('$MAX_RUNTIME_HOURS') * 3600))")"
START_TS="$(date +%s)"
GUARD_LOG="$LOG_ROOT/vast_guard.log"
VASTAI_BIN="/opt/instance-tools/bin/vastai"
DEAD_COUNT=0

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$GUARD_LOG"
}

stop_instance_safely() {
  local reason="$1"
  log "=== TRIGGER FIRED: $reason ==="

  # Stop training session cleanly so exp4 doesn't start
  if tmux has-session -t ea_gigpo 2>/dev/null; then
    log "Stopping tmux session ea_gigpo ..."
    tmux kill-session -t ea_gigpo || true
    sleep 5
  fi
  ray stop --force >/dev/null 2>&1 || true

  # Refresh all 4 figures & summary table before shutdown
  log "Refreshing figures in $PERSIST_DIR/figures ..."
  mkdir -p "$PERSIST_DIR/figures"
  python3 "$PERSIST_DIR/ea_gigpo/plot_results.py" \
    --exp "GRPO:$LOG_ROOT/exp1_grpo_*.log" \
    --exp "GiGPO (Baseline):$LOG_ROOT/exp2_baseline_gigpo_*.log" \
    --exp "EA-GiGPO (Ours):$LOG_ROOT/exp3_ea_gigpo_*.log" \
    --exp "w/o M1 (Anchor+Shrink):$LOG_ROOT/exp4_ablation_no_m1_*.log" \
    --exp "w/o M2 (Entropy Gate):$LOG_ROOT/exp5_ablation_no_m2_*.log" \
    --out-dir "$PERSIST_DIR/figures" >>"$GUARD_LOG" 2>&1 || true

  sync
  sleep 2

  log "Issuing Vast.ai STOP for instance CONTAINER_ID=${CONTAINER_ID:-UNSET} ..."
  if [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ]; then
    "$VASTAI_BIN" stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >>"$GUARD_LOG" 2>&1 || true
    curl -sS -X PUT "https://console.vast.ai/api/v0/instances/${CONTAINER_ID}/" \
      -H "Authorization: Bearer ${CONTAINER_API_KEY}" \
      -H "Content-Type: application/json" \
      -d '{"state":"stopped"}' >>"$GUARD_LOG" 2>&1 || true
    log "Stop request sent. GPU billing halted; disk preserved."
  else
    log "ERROR: CONTAINER_ID or CONTAINER_API_KEY missing; cannot call stop API!"
  fi
  exit 0
}

log "=== vast_guard started | CONTAINER_ID=${CONTAINER_ID:-MISSING} | key_len=${#CONTAINER_API_KEY} | max_hours=$MAX_RUNTIME_HOURS ==="

while true; do
  NOW="$(date +%s)"
  ELAPSED=$((NOW - START_TS))

  # Trigger 1: All 3 headline models trained to Step 60 + 128-game ID/OOD evaluated
  if [ -f "$CKPT_ROOT/exp2_baseline_gigpo/.eval_done_step_60" ] && \
     [ -f "$CKPT_ROOT/exp3_ea_gigpo/.eval_done_step_60" ] && \
     [ -f "$CKPT_ROOT/exp1_grpo/.eval_done_step_60" ]; then
    log "All 3 headline experiments (exp2, exp3, exp1) completed Step 60 + 128-game ID/OOD eval!"
    sleep 20
    stop_instance_safely "ALL_3_HEADLINE_EXPS_DONE"
  fi

  # Trigger 2: Hard runtime budget fuse (keeps >= $1.10 balance for days of stopped disk retention)
  if [ "$ELAPSED" -ge "$MAX_RUNTIME_SEC" ]; then
    stop_instance_safely "MAX_RUNTIME_FUSE_${MAX_RUNTIME_HOURS}H"
  fi

  # Trigger 3: Training tmux session gone for 3 consecutive checks (3 min)
  if tmux has-session -t ea_gigpo 2>/dev/null; then
    DEAD_COUNT=0
  else
    DEAD_COUNT=$((DEAD_COUNT + 1))
    log "WARN: tmux session ea_gigpo not found (count=$DEAD_COUNT/3)"
    if [ "$DEAD_COUNT" -ge 3 ]; then
      stop_instance_safely "TRAINING_SESSION_EXITED"
    fi
  fi

  sleep 60
done
