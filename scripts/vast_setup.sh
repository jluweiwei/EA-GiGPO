#!/usr/bin/env bash
# Fast, clean EA-GiGPO setup on Vast.ai NVIDIA CUDA 12/13 containers using uv + prebuilt flash-attn wheel.
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/workspace/agentic_rl}"
EA_TAR="${EA_TAR:-/workspace/ea_gigpo_update.tar.gz}"

mkdir -p "$WORK_ROOT"/{repos,models,data/verl-agent/text,cache/alfworld,checkpoints,logs,hf_cache,eval_results,figures}

echo "=== [1/7] Hardware & Disk Preflight ==="
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
free -h | head -n 2
df -h /workspace

echo "=== [2/7] Ensure system tools (tmux, git, unzip, curl) ==="
if ! command -v tmux >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1 || ! command -v unzip >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq tmux git unzip curl >/dev/null
fi

echo "=== [3/7] Clone verl-agent & unpack EA-GiGPO suite ==="
VERL_AGENT_DIR="$WORK_ROOT/repos/verl-agent"
if [ ! -d "$VERL_AGENT_DIR/.git" ]; then
  git clone --depth 1 https://github.com/langfengQ/verl-agent.git "$VERL_AGENT_DIR"
fi
if [ -f "$EA_TAR" ]; then
  tar -xzf "$EA_TAR" -C "$WORK_ROOT"
fi

echo "=== [4/7] Create isolated Python 3.12 venv & install vllm==0.11.0 + prebuilt flash-attn ==="
VENV_DIR="$WORK_ROOT/venv"
if [ ! -d "$VENV_DIR" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 --seed "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
PIP_CMD="pip"
if command -v uv >/dev/null 2>&1; then
  PIP_CMD="uv pip"
fi

if ! python3 -c "import vllm" >/dev/null 2>&1; then
  echo "  Installing vllm==0.11.0 ..."
  $PIP_CMD install "vllm==0.11.0"
fi

if ! python3 -c "import flash_attn" >/dev/null 2>&1; then
  echo "  Fetching exact prebuilt flash-attn wheel matching installed PyTorch ..."
  FA_URL="$(python3 - <<'PY'
import json, urllib.request, torch, sys
tv = ".".join(torch.__version__.split("+")[0].split(".")[:2])
abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
py = f"cp{sys.version_info.major}{sys.version_info.minor}"
print(f"Target: torch{tv} cu12 {py} cxx11abi{abi}", file=sys.stderr)
req = urllib.request.Request(
    "https://api.github.com/repos/Dao-AILab/flash-attention/releases?per_page=15",
    headers={"User-Agent": "ea-gigpo-setup"},
)
releases = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
best = None
for rel in releases:
    for a in rel.get("assets", []):
        name = a["name"]
        if (
            name.endswith("linux_x86_64.whl")
            and f"torch{tv}" in name
            and f"-{py}-{py}-" in name
            and f"cxx11abi{abi}" in name
            and "cu12" in name
        ):
            best = a["browser_download_url"]
            break
    if best:
        break
print(best or "")
PY
)"
  if [ -n "$FA_URL" ]; then
    echo "  Installing prebuilt wheel: $FA_URL"
    $PIP_CMD install "$FA_URL"
  else
    echo "  No exact prebuilt wheel found; installing flash-attn from pip..."
    MAX_JOBS=8 pip install flash-attn --no-build-isolation --no-cache-dir
  fi
fi

# Install verl-agent editable (keep vllm/torch untouched) + ALFWorld + RL deps
$PIP_CMD install --no-deps -e "$VERL_AGENT_DIR"
$PIP_CMD install \
  "gymnasium==0.29.1" "stable-baselines3==2.6.0" alfworld \
  "ray[default]<=2.50.0,>=2.41.0" "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
  hydra-core omegaconf codetiming torchdata pyarrow datasets dill pylatexenc \
  "transformers<=4.57.3" accelerate peft huggingface_hub hf_transfer matplotlib

echo "=== [5/7] Write activate_env.sh ==="
cat > "$WORK_ROOT/activate_env.sh" <<EOF
#!/usr/bin/env bash
export PERSIST_DIR="$WORK_ROOT"
export VERL_AGENT_DIR="$WORK_ROOT/repos/verl-agent"
export MODEL_DIR="$WORK_ROOT/models/Qwen2.5-1.5B-Instruct"
export DATA_DIR="$WORK_ROOT/data/verl-agent"
export ALFWORLD_DATA="$WORK_ROOT/cache/alfworld"
export CKPT_ROOT="$WORK_ROOT/checkpoints"
export LOG_ROOT="$WORK_ROOT/logs"
export EVAL_ROOT="$WORK_ROOT/eval_results"
export HF_HOME="$WORK_ROOT/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TOKENIZERS_PARALLELISM=false
export RAY_DEDUP_LOGS=0
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export ARROW_NUM_THREADS=1
export RAY_num_server_call_thread=4
export RAY_worker_num_grpc_internal_threads=2
ulimit -n 65536 2>/dev/null || true
source "$VENV_DIR/bin/activate"
EOF
chmod +x "$WORK_ROOT/activate_env.sh"
# shellcheck disable=SC1091
source "$WORK_ROOT/activate_env.sh"

echo "=== [6/7] Download Qwen2.5-1.5B-Instruct & ALFWorld ==="
if [ ! -f "$MODEL_DIR/config.json" ] || [ ! -f "$MODEL_DIR/tokenizer.json" ]; then
  python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    local_dir=os.environ["MODEL_DIR"],
)
print("Downloaded Qwen2.5-1.5B-Instruct ->", os.environ["MODEL_DIR"])
PY
fi

if [ ! -d "$ALFWORLD_DATA/json_2.1.1/train" ]; then
  alfworld-download -f
fi

echo "=== [7/7] Apply EA-GiGPO patch & run 5-module unit tests ==="
for rel in \
  verl/trainer/config/ppo_trainer.yaml \
  gigpo/core_gigpo.py \
  agent_system/environments/env_manager.py \
  agent_system/multi_turn_rollout/rollout_loop.py \
  verl/trainer/ppo/ray_trainer.py \
  verl/utils/vllm_utils.py \
  verl/workers/sharding_manager/fsdp_vllm.py \
  verl/workers/fsdp_workers.py \
  verl/utils/checkpoint/fsdp_checkpoint_manager.py; do
  cp "$WORK_ROOT/ea_gigpo/patched_verl_agent/$rel" "$VERL_AGENT_DIR/$rel"
done

python3 "$WORK_ROOT/ea_gigpo/test_ea_gigpo.py"
python3 - <<'PY'
import torch, vllm, ray, alfworld, flash_attn
print("READY:", "torch=", torch.__version__, "cuda=", torch.version.cuda,
      "gpus=", torch.cuda.device_count(), "vllm=", vllm.__version__,
      "ray=", ray.__version__, "fa2=", flash_attn.__version__)
PY
echo "=== VAST SETUP COMPLETE ==="
