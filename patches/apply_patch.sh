#!/usr/bin/env bash
# Safely install EA-GiGPO modified source files into an upstream verl-agent checkout and run unit tests.
# Usage: bash patches/apply_patch.sh /path/to/verl-agent
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERL_AGENT_DIR="${1:-${VERL_AGENT_DIR:-/workspace/agentic_rl/repos/verl-agent}}"
PATCH_SRC="$SCRIPT_DIR/patched_verl_agent"

if [ ! -d "$PATCH_SRC" ]; then
  echo "Patch source directory not found: $PATCH_SRC" >&2
  exit 1
fi
if [ ! -d "$VERL_AGENT_DIR" ]; then
  echo "Target verl-agent directory not found: $VERL_AGENT_DIR" >&2
  echo "Usage: bash patches/apply_patch.sh /path/to/verl-agent" >&2
  exit 1
fi

BACKUP_DIR="${VERL_AGENT_DIR}.backup_$(date +%m%d_%H%M)"
mkdir -p "$BACKUP_DIR"

FILES=(
  "verl/trainer/config/ppo_trainer.yaml"
  "gigpo/core_gigpo.py"
  "agent_system/environments/env_manager.py"
  "agent_system/multi_turn_rollout/rollout_loop.py"
  "verl/trainer/ppo/ray_trainer.py"
  "verl/utils/vllm_utils.py"
  "verl/workers/sharding_manager/fsdp_vllm.py"
  "verl/workers/fsdp_workers.py"
  "verl/utils/checkpoint/fsdp_checkpoint_manager.py"
)

echo "Backing up original files to $BACKUP_DIR ..."
for rel in "${FILES[@]}"; do
  if [ -f "$VERL_AGENT_DIR/$rel" ]; then
    mkdir -p "$BACKUP_DIR/$(dirname "$rel")"
    cp "$VERL_AGENT_DIR/$rel" "$BACKUP_DIR/$rel"
  fi
  cp "$PATCH_SRC/$rel" "$VERL_AGENT_DIR/$rel"
  echo "  Updated $rel"
done

echo ""
echo "Running EA-GiGPO 5-module unit test suite ..."
python3 "$REPO_ROOT/tests/test_ea_gigpo.py"
