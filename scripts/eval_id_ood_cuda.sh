#!/usr/bin/env bash
# Portable multi-GPU CUDA evaluator for full ALFWorld ID (valid_seen) & OOD (valid_unseen),
# plus optional Active-Only vs Vanilla rollout latency benchmark on the exact same checkpoint.
#
# Usage:
#   EXP=exp3_ea_gigpo STEP=80 BENCH_ACTIVE_ONLY=1 bash eval_id_ood_cuda.sh
set -euo pipefail

ENV_SH="${ENV_SH:-/workspace/agentic_rl/activate_env.sh}"
# shellcheck disable=SC1090
source "$ENV_SH"

EXP="${EXP:?Set EXP (e.g. exp2_baseline_gigpo or exp3_ea_gigpo)}"
STEP="${STEP:?Set STEP (e.g. 80)}"
EVAL_N="${EVAL_N:-128}"
VAL_WORKERS="${VAL_WORKERS:-64}"
BENCH_ACTIVE_ONLY="${BENCH_ACTIVE_ONLY:-0}"
N_GPUS="${N_GPUS:-$(nvidia-smi -L | wc -l | tr -d ' ')}"

CKPT_PATH="$CKPT_ROOT/$EXP/global_step_${STEP}"
if [ ! -d "$CKPT_PATH" ]; then
  echo "Checkpoint not found: $CKPT_PATH" >&2
  exit 1
fi

VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
if [ "$VRAM_MIB" -ge 40000 ]; then
  VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.45}"
else
  VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.35}"
fi

# Generate temporary N_GPUS-row train parquet (must be divisible by N_GPUS) and EVAL_N-row test parquet
EVAL_DATA_DIR="/tmp/eval_parquet_${EVAL_N}_g${N_GPUS}"
python3 - "$EVAL_DATA_DIR" "$EVAL_N" "$N_GPUS" <<'PY'
import os, sys, datasets
out_dir, eval_n, train_n = sys.argv[1], int(sys.argv[2]), max(1, int(sys.argv[3]))
os.makedirs(out_dir, exist_ok=True)
for split, n, fname in [("train", train_n, "train.parquet"), ("test", eval_n, "test.parquet")]:
    rows = [{
        "data_source": "text",
        "prompt": [{"role": "user", "content": ""}],
        "ability": "agent",
        "extra_info": {"split": split, "index": i},
    } for i in range(n)]
    datasets.Dataset.from_list(rows).to_parquet(os.path.join(out_dir, fname))
PY

run_eval() {
  local SPLIT="$1"      # eval_in_distribution | eval_out_of_distribution
  local ACTIVE="$2"     # True | False
  local TAG="${EXP}_step${STEP}_${SPLIT}_active_${ACTIVE}"
  local LOG_FILE="$LOG_ROOT/eval_${TAG}.log"
  echo "=== Evaluating $TAG ($EVAL_N games, GPUs=$N_GPUS) ==="
  local T0
  T0=$(date +%s)
  cd "$VERL_AGENT_DIR"
  python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files="$EVAL_DATA_DIR/train.parquet" \
    data.val_files="$EVAL_DATA_DIR/test.parquet" \
    data.train_batch_size="$N_GPUS" \
    data.val_batch_size="$VAL_WORKERS" \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$MODEL_DIR" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="$N_GPUS" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="$VLLM_GPU_UTIL" \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    env.env_name=alfworld/AlfredTWEnv \
    env.alfworld.eval_dataset="$SPLIT" \
    env.seed=0 \
    env.max_steps=30 \
    env.rollout.n=1 \
    env.rollout.active_only="$ACTIVE" \
    env.rollout.stuck_patience=0 \
    env.resources_per_worker.num_cpus=0.1 \
    trainer.logger='["console"]' \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.val_before_train=True \
    trainer.val_only=True \
    trainer.save_freq=-1 \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path="$CKPT_PATH" \
    ray_init.num_cpus="${RAY_NUM_CPUS:-16}" \
    2>&1 | tee "$LOG_FILE"
  local T1
  T1=$(date +%s)
  echo ">>> [$TAG] Wall-clock time: $((T1 - T0))s | Log: $LOG_FILE" | tee -a "$LOG_ROOT/eval_timings.txt"
}

run_eval "eval_in_distribution" "True"
run_eval "eval_out_of_distribution" "True"

if [ "$BENCH_ACTIVE_ONLY" = "1" ]; then
  echo ""
  echo "=== System Speedup Bench: active_only=False vs active_only=True on OOD ($EVAL_N games) ==="
  run_eval "eval_out_of_distribution" "False"
fi
