#!/usr/bin/env bash
# Hands-free sequential runner for all 5 EA-GiGPO experiments + 128-game ID/OOD evals + plots.
# Run inside tmux:
#   tmux new -s ea_gigpo 'bash /workspace/agentic_rl/ea_gigpo/vast_queue.sh 2>&1 | tee /workspace/agentic_rl/logs/queue_master.log'
set -euo pipefail

ENV_SH="${ENV_SH:-/workspace/agentic_rl/activate_env.sh}"
# shellcheck disable=SC1090
source "$ENV_SH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOTAL_STEPS="${TOTAL_STEPS:-60}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-10}"
EVAL_N="${EVAL_N:-128}"

# Order: headline pair first (exp2 & exp3), then GRPO baseline, then two ablations
EXPS=(
  "exp2_baseline_gigpo"
  "exp3_ea_gigpo"
  "exp1_grpo"
  "exp4_ablation_no_m1"
  "exp5_ablation_no_m2"
)

STATUS_FILE="$LOG_ROOT/queue_status.txt"
echo "=== EA-GiGPO Vast.ai Master Queue Started at $(date) ===" | tee -a "$STATUS_FILE"
echo "Config: TOTAL_STEPS=$TOTAL_STEPS TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE VAL_BATCH_SIZE=$VAL_BATCH_SIZE EVAL_N=$EVAL_N" | tee -a "$STATUS_FILE"

for EXP in "${EXPS[@]}"; do
  DONE_MARKER="$CKPT_ROOT/$EXP/.eval_done_step_${TOTAL_STEPS}"
  if [ -f "$DONE_MARKER" ]; then
    echo "[SKIP] $EXP already trained & evaluated at step $TOTAL_STEPS." | tee -a "$STATUS_FILE"
    continue
  fi

  echo "" | tee -a "$STATUS_FILE"
  echo "[START TRAIN] $EXP at $(date)" | tee -a "$STATUS_FILE"
  T0=$(date +%s)

  # Ensure clean Ray state between experiments
  ray stop --force >/dev/null 2>&1 || true
  sleep 2

  EXP="$EXP" \
  TOTAL_STEPS="$TOTAL_STEPS" \
  TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE" \
  VAL_BATCH_SIZE="$VAL_BATCH_SIZE" \
  SAVE_FREQ="$SAVE_FREQ" \
  TEST_FREQ="$TEST_FREQ" \
  bash "$SCRIPT_DIR/run_experiments_cuda.sh"

  T1=$(date +%s)
  echo "[DONE TRAIN] $EXP in $((T1 - T0))s at $(date)" | tee -a "$STATUS_FILE"

  # Full 128-game ID & OOD evaluation (plus Active-Only vs Vanilla speedup bench on exp3)
  BENCH_FLAG=0
  if [ "$EXP" = "exp3_ea_gigpo" ]; then
    BENCH_FLAG=1
  fi

  if [ -d "$CKPT_ROOT/$EXP/global_step_${TOTAL_STEPS}" ]; then
    ray stop --force >/dev/null 2>&1 || true
    sleep 2
    echo "[START EVAL] $EXP step $TOTAL_STEPS (ID + OOD, bench=$BENCH_FLAG) at $(date)" | tee -a "$STATUS_FILE"
    EXP="$EXP" STEP="$TOTAL_STEPS" EVAL_N="$EVAL_N" BENCH_ACTIVE_ONLY="$BENCH_FLAG" \
      bash "$SCRIPT_DIR/eval_id_ood_cuda.sh"
    touch "$DONE_MARKER"
    echo "[DONE EVAL] $EXP at $(date)" | tee -a "$STATUS_FILE"

    # Keep full resumable ckpt for headline pair (exp2 & exp3); prune bulky optimizer states
    # for exp1/exp4/exp5 AFTER eval passes so 100GB container disk stays safely <60% full.
    if [ "$EXP" != "exp2_baseline_gigpo" ] && [ "$EXP" != "exp3_ea_gigpo" ]; then
      echo "[PRUNE] Removing optimizer shards for $EXP to preserve disk space..." | tee -a "$STATUS_FILE"
      rm -f "$CKPT_ROOT/$EXP/global_step_${TOTAL_STEPS}"/actor/optim_world_size_*.pt || true
    fi
  else
    echo "[WARN] Expected checkpoint global_step_${TOTAL_STEPS} missing for $EXP; skipping eval." | tee -a "$STATUS_FILE"
  fi

  df -h /workspace | tail -n 1 | tee -a "$STATUS_FILE"

  # Incrementally refresh figures after every completed experiment
  mkdir -p "$PERSIST_DIR/figures"
  python3 "$SCRIPT_DIR/plot_results.py" \
    --exp "GRPO:$LOG_ROOT/exp1_grpo_*.log" \
    --exp "GiGPO (Baseline):$LOG_ROOT/exp2_baseline_gigpo_*.log" \
    --exp "EA-GiGPO (Ours):$LOG_ROOT/exp3_ea_gigpo_*.log" \
    --exp "w/o M1 (Anchor+Shrink):$LOG_ROOT/exp4_ablation_no_m1_*.log" \
    --exp "w/o M2 (Entropy Gate):$LOG_ROOT/exp5_ablation_no_m2_*.log" \
    --out-dir "$PERSIST_DIR/figures" || true
done

echo "" | tee -a "$STATUS_FILE"
echo "[PLOTTING] Generating 4 publication figures & summary table..." | tee -a "$STATUS_FILE"
mkdir -p "$PERSIST_DIR/figures"
python3 "$SCRIPT_DIR/plot_results.py" \
  --exp "GRPO:$LOG_ROOT/exp1_grpo_*.log" \
  --exp "GiGPO (Baseline):$LOG_ROOT/exp2_baseline_gigpo_*.log" \
  --exp "EA-GiGPO (Ours):$LOG_ROOT/exp3_ea_gigpo_*.log" \
  --exp "w/o M1 (Anchor+Shrink):$LOG_ROOT/exp4_ablation_no_m1_*.log" \
  --exp "w/o M2 (Entropy Gate):$LOG_ROOT/exp5_ablation_no_m2_*.log" \
  --out-dir "$PERSIST_DIR/figures" || true

echo "=== ALL 5 EXPERIMENTS + EVALS + PLOTS COMPLETE AT $(date) ===" | tee -a "$STATUS_FILE"
