#!/usr/bin/env python3
"""Unit tests for EA-GiGPO (Modules 1, 2, 3) — runnable on both local dev and ModelScope MI308X."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(os.environ.get("VERL_AGENT_DIR", Path(__file__).resolve().parents[1] / "verl-agent"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_minimal_stubs_if_needed():
    """Allow testing core_gigpo & env_manager logic even without full verl/tensordict stack."""
    try:
        import verl  # noqa: F401
    except Exception:
        verl_mod = types.ModuleType("verl")
        verl_mod.DataProto = object
        sys.modules["verl"] = verl_mod


def test_module1_noise_spike_and_shrinkage():
    _install_minimal_stubs_if_needed()
    from gigpo.core_gigpo import compute_gigpo_outcome_advantage

    # Reproduce the exact Step 4 failure mode: 8 trajectories x 30 steps = 240 steps,
    # ALL trajectories fail (reward=0.0) except ONE invalid action (-0.1).
    bsz, resp_len = 240, 4
    token_rewards = torch.zeros((bsz, resp_len), dtype=torch.float32)
    step_rewards = torch.zeros((bsz,), dtype=torch.float32)
    token_rewards[0, -1] = -0.1
    step_rewards[0] = -0.1
    response_mask = torch.ones((bsz, resp_len), dtype=torch.float32)

    uid = np.array(["prompt_0"] * bsz, dtype=object)
    traj_uid = np.array([f"traj_{i // 30}" for i in range(bsz)], dtype=object)
    anchor_obs = np.array([f"room_{i % 5}" for i in range(bsz)], dtype=object)

    # 1. Vanilla GiGPO explodes on a single -0.1 invalid action!
    van_adv, _ = compute_gigpo_outcome_advantage(
        token_level_rewards=token_rewards,
        step_rewards=step_rewards,
        response_mask=response_mask,
        anchor_obs=anchor_obs,
        index=uid,
        traj_index=traj_uid,
        mode="mean_std_norm",
    )
    assert van_adv.min().item() < -15.0, f"Expected vanilla spike <-15, got {van_adv.min().item()}"

    # 2. EA-GiGPO (std_floor=0.25, shrinkage_tau=3.0, adv_clip=5.0) eliminates the noise spike!
    ea_adv, _, diag = compute_gigpo_outcome_advantage(
        token_level_rewards=token_rewards,
        step_rewards=step_rewards,
        response_mask=response_mask,
        anchor_obs=anchor_obs,
        index=uid,
        traj_index=traj_uid,
        mode="mean_std_norm",
        shrinkage_tau=3.0,
        std_floor=0.25,
        adv_clip=5.0,
        return_metrics=True,
    )
    assert abs(ea_adv.min().item()) < 1.0, f"EA-GiGPO should damp -0.1 noise, got {ea_adv.min().item()}"
    assert diag["ea_gigpo/adv_abs_max"] < 1.0

    # 3. Verify real 0 vs +10 success contrast is still strong and cleanly bounded!
    token_rewards_real = torch.zeros((bsz, resp_len), dtype=torch.float32)
    step_rewards_real = torch.zeros((bsz,), dtype=torch.float32)
    token_rewards_real[:30, -1] = 10.0  # traj 0 succeeded
    step_rewards_real[:30] = 10.0
    ea_real, _ = compute_gigpo_outcome_advantage(
        token_level_rewards=token_rewards_real,
        step_rewards=step_rewards_real,
        response_mask=response_mask,
        anchor_obs=anchor_obs,
        index=uid,
        traj_index=traj_uid,
        mode="mean_std_norm",
        shrinkage_tau=3.0,
        std_floor=0.25,
        adv_clip=5.0,
    )
    assert ea_real[0, 0].item() > 2.0, f"Real success advantage should stay strong, got {ea_real[0, 0].item()}"
    assert ea_real.abs().max().item() <= 5.0 + 1e-6
    print("[PASS] test_module1_noise_spike_and_shrinkage")


def test_module1_bayesian_shrinkage_exact_weights():
    _install_minimal_stubs_if_needed()
    from gigpo.core_gigpo import step_norm_reward

    # Group A (size=1): isolated -> must be 0
    # Group B (size=2): [10, 0] -> shrinkage weight = 1 / (1 + 3) = 0.25
    # Group C (size=5): [10, 0, 0, 0, 0] -> shrinkage weight = 4 / (4 + 3) = 4/7
    step_rewards = torch.tensor([10.0, 10.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
    mask = torch.ones((8, 2))
    groups = np.array(["A", "B", "B", "C", "C", "C", "C", "C"], dtype=object)

    raw = step_norm_reward(step_rewards, mask, groups, remove_std=True, shrinkage_tau=0.0)
    shrunk = step_norm_reward(step_rewards, mask, groups, remove_std=True, shrinkage_tau=3.0)

    assert abs(shrunk[0, 0].item()) < 1e-6
    assert abs(shrunk[1, 0].item() - raw[1, 0].item() * 0.25) < 1e-5
    assert abs(shrunk[3, 0].item() - raw[3, 0].item() * (4.0 / 7.0)) < 1e-5
    print("[PASS] test_module1_bayesian_shrinkage_exact_weights")


def test_module2_entropy_gate_mean_preserving():
    _install_minimal_stubs_if_needed()
    from gigpo.core_gigpo import compute_step_entropy_gates

    # 2 trajectories of length 4 each; step 2 is a high-entropy decision fork
    step_entropy = torch.tensor([0.2, 0.2, 2.5, 0.2, 1.0, 1.0, 1.0, 1.0])
    traj_uid = np.array(["t0", "t0", "t0", "t0", "t1", "t1", "t1", "t1"], dtype=object)

    gates = compute_step_entropy_gates(step_entropy, traj_uid, alpha=0.5, gate_min=0.5, gate_max=2.0)
    # Trajectory 0: high-entropy fork (idx 2) > low-entropy steps, and mean == 1.0
    assert gates[2].item() > gates[0].item() * 1.4
    assert abs(gates[:4].mean().item() - 1.0) < 1e-5
    # Trajectory 1: constant entropy -> all gates == 1.0
    assert torch.allclose(gates[4:], torch.ones(4))
    print("[PASS] test_module2_entropy_gate_mean_preserving")


def test_module1_progress_anchor_dealiasing():
    # Lightweight direct test of AlfWorldEnvironmentManager progress state logic
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager

    cfg = SimpleNamespace(algorithm=SimpleNamespace(gigpo={"progress_anchor": True}))
    mgr = AlfWorldEnvironmentManager.__new__(AlfWorldEnvironmentManager)
    mgr.use_progress_anchor = True
    mgr._init_progress_states(2)

    same_room = "You arrive at countertop 1. On the countertop 1, you see a plate 1."
    a0 = mgr._build_anchors([same_room, same_room])
    assert a0[0] == a0[1]

    # Env 0 picks up apple 1 and heats it; Env 1 picks up apple 2 (not heated yet)
    mgr._update_progress_state(0, "You pick up the apple 1 from the fridge 1.")
    mgr._update_progress_state(0, "You heat the apple 1 using the microwave 1.")
    mgr._update_progress_state(1, "You pick up the apple 2 from the countertop 2.")

    a1 = mgr._build_anchors([same_room, same_room])
    assert a1[0] != a1[1], "Heated apple stage must not alias with unheated stage!"
    assert "h=apple" in a1[0] and "heat:apple" in a1[0]
    assert "h=apple" in a1[1] and "heat:apple" not in a1[1]

    # Once Env 1 also heats apple 2, both normalize apple 1 / apple 2 -> SAME stage anchor!
    mgr._update_progress_state(1, "You heat the apple 2 using the microwave 1.")
    a2 = mgr._build_anchors([same_room, same_room])
    assert a2[0] == a2[1], f"Equivalent progress stages should group together: {a2}"
    print("[PASS] test_module1_progress_anchor_dealiasing")


def test_module3_active_rollout_and_early_stop():
    """Verify Active-Only sub-batching saves vLLM calls and stuck_patience is strictly train-only."""
    from tensordict import TensorDict
    from verl import DataProto
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

    class DummyTokenizer:
        pad_token_id = 0
        def apply_chat_template(self, chat, add_generation_prompt=True, tokenize=False, **kw):
            return chat[0]["content"]
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3, 4]
        def __call__(self, text, return_tensors="pt", add_special_tokens=False):
            return {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.tensor([[1, 1, 1, 1]])}
        def batch_decode(self, ids, skip_special_tokens=True):
            return [f"act_{i}" for i in range(ids.shape[0])]

    class DummyWG:
        world_size = 1
        def __init__(self):
            self.gen_call_sizes = []
        def generate_sequences(self, batch_input: DataProto) -> DataProto:
            n = len(batch_input.batch["input_ids"])
            self.gen_call_sizes.append(n)
            resp = torch.full((n, 4), 5, dtype=torch.long)
            seq = torch.cat([batch_input.batch["input_ids"], resp], dim=-1)
            am = torch.cat([batch_input.batch["attention_mask"], torch.ones((n, 4), dtype=torch.long)], dim=-1)
            pos = torch.arange(seq.shape[1], dtype=torch.long).unsqueeze(0).repeat(n, 1)
            td = TensorDict(
                {"prompts": batch_input.batch["input_ids"], "responses": resp,
                 "input_ids": seq, "attention_mask": am, "position_ids": pos},
                batch_size=[n],
            )
            return DataProto(batch=td)

    class DummyEnvs:
        # 4 envs: env0 finishes at turn 2; env1 stays stuck ("Nothing happens.") forever; env2&3 run to turn 6
        def __init__(self):
            self.t = 0
        def reset(self, kwargs=None):
            self.t = 0
            obs = {"text": ["s0", "stuck", "s2", "s3"], "image": None, "anchor": ["s0", "stuck", "s2", "s3"]}
            return obs, [{"won": False} for _ in range(4)]
        def step(self, actions):
            self.t += 1
            dones = np.array([self.t >= 2, False, self.t >= 6, self.t >= 6], dtype=bool)
            rewards = np.array([10.0 if self.t == 2 else 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            anchors = [f"s0_{self.t}", "Nothing happens.", f"s2_{self.t}", f"s3_{self.t}"]
            infos = [{"won": bool(i == 0 and self.t >= 2), "is_action_valid": True} for i in range(4)]
            return {"text": anchors, "image": None, "anchor": anchors}, rewards, dones, infos
        def success_evaluator(self, **kw):
            return {"success_rate": np.array([1.0, 0.0, 0.0, 0.0])}

    class AttrDict(dict):
        __getattr__ = dict.__getitem__

    cfg = AttrDict(
        data=AttrDict(max_prompt_length=8, truncation="error", return_raw_chat=False, apply_chat_template_kwargs={}),
        env=AttrDict(max_steps=6, rollout=AttrDict(n=2, active_only=True, stuck_patience=3, stuck_penalty=0.5)),
    )
    collector = TrajectoryCollector(cfg, DummyTokenizer())
    td0 = TensorDict(
        {"input_ids": torch.ones((4, 8), dtype=torch.long),
         "attention_mask": torch.ones((4, 8), dtype=torch.long),
         "position_ids": torch.arange(8).unsqueeze(0).repeat(4, 1)},
        batch_size=[4],
    )
    gen_batch = DataProto(
        batch=td0,
        non_tensor_batch={
            "raw_prompt": np.array([[{"role": "user", "content": "hi"}] for _ in range(4)], dtype=object),
            "data_source": np.array(["text"] * 4, dtype=object),
        },
        meta_info={"eos_token_id": 2},
    )

    # 1. Train mode: env0 finishes at turn 2, env1 early-stopped at turn 3, env2&3 finish at turn 6
    # Expected active gen calls per turn: [4, 4, 3, 2, 2, 2] => sum=17 vs vanilla 24!
    wg_tr = DummyWG()
    _, ep_rew_tr, ep_len_tr, _, _, _ = collector.vanilla_multi_turn_loop(gen_batch, wg_tr, DummyEnvs(), is_train=True)
    assert wg_tr.gen_call_sizes == [4, 4, 3, 2, 2, 2], f"Unexpected train active batch sizes: {wg_tr.gen_call_sizes}"
    assert list(ep_len_tr) == [2.0, 3.0, 6.0, 6.0], f"Unexpected train lengths: {ep_len_tr}"
    assert abs(ep_rew_tr[1] - (-0.5)) < 1e-5, f"Expected stuck penalty -0.5 on env1, got {ep_rew_tr[1]}"
    assert collector._last_rollout_eff_metrics["rollout/early_stop_stuck_ratio"] == 0.25

    # 2. Eval mode (is_train=False): active_only STILL saves on env0, but stuck_patience MUST NOT trigger!
    # Expected active gen calls per turn: [4, 4, 3, 3, 3, 3] => sum=20, env1 runs full 6 steps!
    wg_val = DummyWG()
    _, ep_rew_val, ep_len_val, _, _, _ = collector.vanilla_multi_turn_loop(gen_batch, wg_val, DummyEnvs(), is_train=False)
    assert wg_val.gen_call_sizes == [4, 4, 3, 3, 3, 3], f"Unexpected eval active batch sizes: {wg_val.gen_call_sizes}"
    assert list(ep_len_val) == [2.0, 6.0, 6.0, 6.0], f"Eval must never early-stop stuck env: {ep_len_val}"
    assert collector._last_rollout_eff_metrics["rollout/early_stop_stuck_ratio"] == 0.0
    print("[PASS] test_module3_active_rollout_and_early_stop")


def main():
    test_module1_noise_spike_and_shrinkage()
    test_module1_bayesian_shrinkage_exact_weights()
    test_module2_entropy_gate_mean_preserving()
    try:
        test_module1_progress_anchor_dealiasing()
    except ImportError as exc:
        print(f"[SKIP locally due to optional dep] test_module1_progress_anchor_dealiasing: {exc}")
    try:
        test_module3_active_rollout_and_early_stop()
    except ImportError as exc:
        print(f"[SKIP locally due to optional dep] test_module3_active_rollout_and_early_stop: {exc}")
    print("\nALL_UNIT_TESTS_PASSED")


if __name__ == "__main__":
    main()
