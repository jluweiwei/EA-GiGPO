#!/usr/bin/env bash
# Portable NVIDIA CUDA launcher for all 5 controlled EA-GiGPO experiments (1x or 2x GPU).
# Auto-tunes offload & vLLM memory based on per-GPU VRAM (48GB vs 24GB).
#
# Usage:
#   EXP=exp2_baseline_gigpo TOTAL_STEPS=80 TRAIN_BATCH_SIZE=8 bash run_experiments_cuda.sh
set -euo pipefail

ENV_SH="${ENV_SH:-/workspace/agentic_rl/activate_env.sh}"
# shellcheck disable=SC1090
source "$ENV_SH"

EXP="${EXP:?Set EXP: exp1_grpo | exp2_baseline_gigpo | exp3_ea_gigpo | exp4_ablation_no_m1 | exp5_ablation_no_m2}"
TOTAL_STEPS="${TOTAL_STEPS:-80}"
SAVE_FREQ="${SAVE_FREQ:-20}"
TEST_FREQ="${TEST_FREQ:-10}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
GROUP_SIZE="${GROUP_SIZE:-8}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
MAX_STEPS="${MAX_STEPS:-30}"
N_GPUS="${N_GPUS:-$(nvidia-smi -L | wc -l | tr -d ' ')}"

# Detect per-GPU VRAM (MiB) to auto-select safe & fast memory settings
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
if [ "$VRAM_MIB" -ge 40000 ]; then
  # 48GB+ per GPU (e.g. 2x RTX 4090 48GB or 1x 4090 48GB): zero CPU offload, full speed!
  VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.42}"
  REF_OFFLOAD="${REF_OFFLOAD:-False}"
  OPT_OFFLOAD="${OPT_OFFLOAD:-False}"
  MAX_TOK_LEN="${MAX_TOK_LEN:-16384}"
  MICRO_BSZ="${MICRO_BSZ:-32}"
else
  # 24GB per GPU (e.g. 2x RTX 4090 24GB): safe FSDP + vLLM colocation without OOM
  VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.35}"
  REF_OFFLOAD="${REF_OFFLOAD:-True}"
  OPT_OFFLOAD="${OPT_OFFLOAD:-True}"
  MAX_TOK_LEN="${MAX_TOK_LEN:-12288}"
  MICRO_BSZ="${MICRO_BSZ:-16}"
fi

# Scale PPO mini-batch proportionally to rollout batch (8x8 -> 128, 16x8 -> 256)
if [ "$TRAIN_BATCH_SIZE" -le 8 ]; then
  PPO_MINI_BSZ="${PPO_MINI_BSZ:-128}"
else
  PPO_MINI_BSZ="${PPO_MINI_BSZ:-256}"
fi

# Ensure dummy train/test parquet match exact TRAIN_BATCH_SIZE and VAL_BATCH_SIZE
python3 - "$TRAIN_BATCH_SIZE" "$VAL_BATCH_SIZE" <<'PY'
import os, sys, datasets
train_n, val_n = int(sys.argv[1]), int(sys.argv[2])
out_dir = os.path.join(os.environ["DATA_DIR"], "text")
os.makedirs(out_dir, exist_ok=True)
for split, n, fname in [("train", train_n, "train.parquet"), ("test", val_n, "test.parquet")]:
    p = os.path.join(out_dir, fname)
    if os.path.exists(p):
        ds = datasets.Dataset.from_parquet(p)
        if len(ds) == n:
            continue
    rows = [{
        "data_source": "text",
        "prompt": [{"role": "user", "content": ""}],
        "ability": "agent",
        "extra_info": {"split": split, "index": i},
    } for i in range(n)]
    datasets.Dataset.from_list(rows).to_parquet(p)
PY

EXTRA_ARGS=()
case "$EXP" in
  exp1_grpo)
    EXTRA_ARGS+=(
      algorithm.adv_estimator=grpo
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.2
      env.rollout.active_only=False
      env.rollout.stuck_patience=0
    )
    ;;
  exp2_baseline_gigpo)
    EXTRA_ARGS+=(
      algorithm.adv_estimator=gigpo
      algorithm.gigpo.mode=mean_std_norm
      algorithm.gigpo.step_advantage_w=1.0
      algorithm.gigpo.progress_anchor=False
      algorithm.gigpo.shrinkage_tau=0.0
      algorithm.gigpo.std_floor=0.0
      algorithm.gigpo.adv_clip=null
      algorithm.gigpo.entropy_gate_alpha=0.0
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.2
      env.rollout.active_only=False
      env.rollout.stuck_patience=0
    )
    ;;
  exp3_ea_gigpo)
    EXTRA_ARGS+=(
      algorithm.adv_estimator=gigpo
      algorithm.gigpo.mode=mean_std_norm
      algorithm.gigpo.step_advantage_w=1.0
      algorithm.gigpo.progress_anchor=True
      algorithm.gigpo.shrinkage_tau=3.0
      algorithm.gigpo.std_floor=0.25
      algorithm.gigpo.adv_clip=5.0
      algorithm.gigpo.entropy_gate_alpha=0.5
      algorithm.gigpo.entropy_gate_min=0.5
      algorithm.gigpo.entropy_gate_max=2.0
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.28
      env.rollout.active_only=True
      env.rollout.stuck_patience=4
      env.rollout.stuck_penalty=0.2
    )
    ;;
  exp4_ablation_no_m1)
    EXTRA_ARGS+=(
      algorithm.adv_estimator=gigpo
      algorithm.gigpo.mode=mean_std_norm
      algorithm.gigpo.step_advantage_w=1.0
      algorithm.gigpo.progress_anchor=False
      algorithm.gigpo.shrinkage_tau=0.0
      algorithm.gigpo.std_floor=0.0
      algorithm.gigpo.adv_clip=null
      algorithm.gigpo.entropy_gate_alpha=0.5
      algorithm.gigpo.entropy_gate_min=0.5
      algorithm.gigpo.entropy_gate_max=2.0
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.28
      env.rollout.active_only=True
      env.rollout.stuck_patience=4
      env.rollout.stuck_penalty=0.2
    )
    ;;
  exp5_ablation_no_m2)
    EXTRA_ARGS+=(
      algorithm.adv_estimator=gigpo
      algorithm.gigpo.mode=mean_std_norm
      algorithm.gigpo.step_advantage_w=1.0
      algorithm.gigpo.progress_anchor=True
      algorithm.gigpo.shrinkage_tau=3.0
      algorithm.gigpo.std_floor=0.25
      algorithm.gigpo.adv_clip=5.0
      algorithm.gigpo.entropy_gate_alpha=0.0
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.2
      env.rollout.active_only=True
      env.rollout.stuck_patience=4
      env.rollout.stuck_penalty=0.2
    )
    ;;
  *)
    echo "Unknown EXP: $EXP" >&2
    exit 1
    ;;
esac

CKPT_DIR="$CKPT_ROOT/$EXP"
LOG_FILE="$LOG_ROOT/${EXP}_$(date +%m%d_%H%M).log"
mkdir -p "$CKPT_DIR" "$LOG_ROOT"

echo "=== Running $EXP | GPUs=$N_GPUS (VRAM=${VRAM_MIB}MiB) | batch=${TRAIN_BATCH_SIZE}x${GROUP_SIZE} | steps=$TOTAL_STEPS ==="
echo "    vllm_util=$VLLM_GPU_UTIL ref_offload=$REF_OFFLOAD opt_offload=$OPT_OFFLOAD max_tok=$MAX_TOK_LEN"
echo "    Checkpoint: $CKPT_DIR | Log: $LOG_FILE"

cd "$VERL_AGENT_DIR"
python3 -m verl.trainer.main_ppo \
  algorithm.use_kl_in_reward=False \
  algorithm.gamma=0.95 \
  data.train_files="$DATA_DIR/text/train.parquet" \
  data.val_files="$DATA_DIR/text/test.parquet" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.val_batch_size="$VAL_BATCH_SIZE" \
  data.max_prompt_length=2048 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="$MODEL_DIR" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BSZ" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO_BSZ" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_TOK_LEN" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.use_invalid_action_penalty=True \
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OPT_OFFLOAD" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$VLLM_GPU_UTIL" \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO_BSZ" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_TOK_LEN" \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO_BSZ" \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$MAX_TOK_LEN" \
  actor_rollout_ref.ref.fsdp_config.param_offload="$REF_OFFLOAD" \
  env.env_name=alfworld/AlfredTWEnv \
  env.seed=0 \
  env.max_steps="$MAX_STEPS" \
  env.rollout.n="$GROUP_SIZE" \
  env.resources_per_worker.num_cpus=0.1 \
  trainer.critic_warmup=0 \
  trainer.logger='["console"]' \
  trainer.project_name="ea_gigpo" \
  trainer.experiment_name="$EXP" \
  trainer.n_gpus_per_node="$N_GPUS" \
  trainer.nnodes=1 \
  trainer.val_before_train=True \
  trainer.test_freq="$TEST_FREQ" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.total_epochs="$((TOTAL_STEPS + 5))" \
  trainer.total_training_steps="$TOTAL_STEPS" \
  trainer.default_local_dir="$CKPT_DIR" \
  trainer.resume_mode=auto \
  trainer.max_actor_ckpt_to_keep=1 \
  ray_init.num_cpus="${RAY_NUM_CPUS:-16}" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$LOG_FILE"
