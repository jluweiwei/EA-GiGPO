# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import torch
from collections import defaultdict, Counter
from verl import DataProto
import uuid

from difflib import SequenceMatcher
from typing import Sequence, List, Dict, Any


"""
Core functions to implement the GiGPO algorithm (https://arxiv.org/abs/2505.10978).
The function implemented in this file should be used by trainer with different distributed strategies to implement GiGPO.
"""

# ---------------------------------------------------------- #
# --------------- General Functions of GiGPO --------------- #
# ---------------------------------------------------------- #
def to_hashable(x):
    """Convert an object into a hashable type (used for clustering/grouping)."""
    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")

def summarize_group_size(group_size: list):
    """
    Summarize the dynamics of step-level group.
    Args:
        group_size : List[int]
    """
    counts = Counter(group_size)
    total = sum(counts.values())
    max_size = max(counts)

    summary = {}
    for size in range(1, max_size + 1):
        cnt = counts.get(size, 0)
        prop = cnt / total if total > 0 else 0
        summary[size] = (cnt, prop)

    print("Summary of step-level group sizes:")
    print("Size | Count | Proportion")
    print("-------------------------")
    for size, (cnt, prop) in summary.items():
        if prop:
            print(f"{size:>4} | {cnt:>5} | {prop:>9.2%}")
            
def are_similar(a: str, b: str, threshold: float = 0.95) -> bool:
    """
    Check whether two text observations are similar enough.
    
    Args:
        a, b (str): Input strings to compare.
        threshold (float): Minimum similarity ratio.
    
    Returns:
        bool: True if similarity >= threshold.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("Only text-based observations are supported for similarity-based GiGPO in this version.")
    return SequenceMatcher(None, a, b).ratio() >= threshold

def compute_step_discounted_returns(batch: DataProto, gamma: float):
    """
    Compute discounted returns for each trajectory. (Eq. 5 in the paper)
    
    Args:
        batch (DataProto): Input batch.
        gamma (float): Discount factor.
    
    Returns:
        torch.Tensor: Discounted returns.
    """
    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    active_masks = batch.non_tensor_batch['active_masks'].astype(np.float32)
    returns_by_traj = {}
    unique_traj_uids = np.unique(traj_uids)
    for uid in unique_traj_uids:
        # Get indices for this trajectory
        traj_indices = np.where(traj_uids == uid)[0]
        
        # Extract rewards and masks for this trajectory
        traj_rewards = rewards[traj_indices]
        traj_active_masks = active_masks[traj_indices]
        assert traj_active_masks.all(), "active_masks should be all 1s for the same trajectory"
        
        # Calculate returns
        traj_returns = np.zeros_like(traj_rewards)
        running_return = 0
        
        # Calculate returns from the end to the start
        for t in reversed(range(len(traj_rewards))):
            running_return = traj_rewards[t] + gamma * running_return
            traj_returns[t] = running_return
        
        # Store the results
        returns_by_traj[uid] = traj_returns
    
    # Recombine the returns into the original batch order
    all_returns = np.zeros_like(rewards)
    for i, uid in enumerate(traj_uids):
        traj_indices = np.where(traj_uids == uid)[0]
        idx_in_traj = np.where(traj_indices == i)[0][0]  # Find position of i in its trajectory
        all_returns[i] = returns_by_traj[uid][idx_in_traj]
    
    all_returns = torch.tensor(all_returns, dtype=torch.float32, device=batch.batch['input_ids'].device)
    return all_returns

# ---------------------------------------------------------- #
# ---------------- Core Functions of GiGPO ----------------- #
# ---------------------------------------------------------- #

def compute_gigpo_outcome_advantage(token_level_rewards: torch.Tensor,
                                   step_rewards: torch.Tensor,
                                   response_mask: torch.Tensor,
                                   anchor_obs: np.array,
                                   index: np.array,
                                   traj_index: np.array,
                                   epsilon: float = 1e-6,
                                   step_advantage_w: float = 1.0,
                                   mode: str = "mean_norm",
                                   enable_similarity: bool = False,
                                   similarity_thresh: float = 0.95,
                                   shrinkage_tau: float = 0.0,
                                   std_floor: float = 0.0,
                                   adv_clip: float = None,
                                   step_entropy: torch.Tensor = None,
                                   entropy_gate_alpha: float = 0.0,
                                   entropy_gate_min: float = 0.5,
                                   entropy_gate_max: float = 2.0,
                                   return_metrics: bool = False,
                                   ):
    """
    Compute advantages for GiGPO and EA-GiGPO (Entropy- & State-Aware GiGPO).
    When shrinkage_tau=0, std_floor=0, adv_clip=None, entropy_gate_alpha=0,
    behavior is identical to vanilla GiGPO (https://arxiv.org/abs/2505.10978).
    """
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Episode-level relative advantages (with optional std_floor to prevent all-fail noise spikes).
    episode_advantages = episode_norm_reward(
        token_level_rewards, response_mask, index, traj_index,
        epsilon=epsilon, remove_std=remove_std, std_floor=std_floor,
    )

    # Anchor state grouping.
    step_group_uids, group_stats = build_step_group(
        anchor_obs, index, enable_similarity, similarity_thresh, return_stats=True
    )

    # Step-level relative advantages (with optional Bayesian shrinkage + std_floor).
    step_advantages = step_norm_reward(
        step_rewards, response_mask, step_group_uids,
        epsilon=epsilon, remove_std=remove_std,
        shrinkage_tau=shrinkage_tau, std_floor=std_floor,
    )

    # Joint advantages.
    scores = episode_advantages + step_advantage_w * step_advantages

    # EA-GiGPO Module 2: mean-preserving trajectory-relative step-entropy gating.
    gate_stats = {}
    if entropy_gate_alpha > 0.0 and step_entropy is not None:
        gates = compute_step_entropy_gates(
            step_entropy=step_entropy,
            traj_index=traj_index,
            alpha=entropy_gate_alpha,
            gate_min=entropy_gate_min,
            gate_max=entropy_gate_max,
            epsilon=epsilon,
        )
        scores = scores * gates.unsqueeze(-1)
        gate_stats = {
            "ea_gigpo/entropy_gate_mean": gates.mean().item(),
            "ea_gigpo/entropy_gate_std": gates.std(unbiased=False).item(),
            "ea_gigpo/entropy_gate_max": gates.max().item(),
            "ea_gigpo/entropy_gate_min": gates.min().item(),
        }

    # EA-GiGPO Module 1c: symmetric safety clip on final advantages.
    if adv_clip is not None and adv_clip > 0.0:
        scores = torch.clamp(scores, min=-float(adv_clip), max=float(adv_clip)) * response_mask

    if return_metrics:
        valid_adv = scores[response_mask.bool()] if response_mask.any() else scores.flatten()
        diag = {
            "ea_gigpo/step_group_avg_size": group_stats["avg_size"],
            "ea_gigpo/step_group_nontrivial_ratio": group_stats["nontrivial_ratio"],
            "ea_gigpo/adv_abs_max": valid_adv.abs().max().item() if valid_adv.numel() > 0 else 0.0,
            "ea_gigpo/adv_std": valid_adv.std(unbiased=False).item() if valid_adv.numel() > 1 else 0.0,
        }
        diag.update(gate_stats)
        return scores, scores, diag
    return scores, scores


def compute_step_entropy_gates(
    step_entropy: torch.Tensor,
    traj_index: np.array,
    alpha: float = 0.5,
    gate_min: float = 0.5,
    gate_max: float = 2.0,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Compute mean-preserving, trajectory-relative step-entropy gates.
    High-entropy decision forks within a trajectory receive higher weight;
    low-entropy boilerplate steps receive lower weight, while mean(gate)==1 per trajectory.
    """
    with torch.no_grad():
        ent = step_entropy.float()
        gates = torch.ones_like(ent)
        traj2locs = defaultdict(list)
        for i, tid in enumerate(traj_index):
            traj2locs[tid].append(i)
        for locs in traj2locs.values():
            if len(locs) < 2:
                continue
            idx_t = torch.tensor(locs, dtype=torch.long, device=ent.device)
            h = ent[idx_t]
            h_mean = h.mean()
            h_std = h.std(unbiased=False)
            if h_std.item() < 1e-5:
                continue
            z = (h - h_mean) / (h_std + epsilon)
            g = torch.clamp(1.0 + alpha * z, min=gate_min, max=gate_max)
            g = g / g.mean().clamp_min(epsilon)
            gates[idx_t] = g
    return gates.to(dtype=step_entropy.dtype)


def episode_norm_reward(token_level_rewards: torch.Tensor,
                        response_mask: torch.Tensor,
                        index: np.array,
                        traj_index: np.array,
                        epsilon: float = 1e-6,
                        remove_std: bool = True,
                        compute_mean_std_cross_steps: bool = True,
                        std_floor: float = 0.0,
                        ):
    """
    Compute episode-level advantage using mean-std normalization for GiGPO.
    (with only one scalar reward for each episode).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        index: `(np.array)`
            shape: (bs,)
        traj_index: `(np.array)`
            shape: (bs,)
        epsilon: float
            A small value to avoid division by zero.
        remove_std: bool
            If True, the standard deviation is removed from the normalization.
        compute_mean_std_cross_steps: bool
            If True (more stable), the mean and std are computed across steps within one group. 
            If False (i.e., standard episode-level adv), the mean and std are computed across trajectories within one group.
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                denom = torch.clamp(id2std[index[i]], min=std_floor) + epsilon if std_floor > 0.0 else (id2std[index[i]] + epsilon)
                scores[i] = (scores[i] - id2mean[index[i]]) / denom
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return episode_advantages


def build_step_group(anchor_obs: np.array, index: np.array, enable_similarity: bool = False, similarity_thresh: float = 0.95, summarize: bool = False, return_stats: bool = False):
    """
    Group observations by index and then cluster identical observations within each index group.
    Assigns a unique step_group_uid (UUID) to each cluster.
    
    Parameters:
    -----------
    anchor_obs : np.array
        Array of observation strings
    index : np.array
        Array of episode_group_uid
    summarize : bool
        Whether to summarize the group sizes (default: True)
    enable_similarity : bool
        Whether to enable similarity-based step-level grouping (default: False)
    similarity_thresh : float
        Threshold for similarity to consider two observations as identical (default: 1.0, meaning exact match)
    
    Returns:
    --------
    np.array
        Array of step_group_uid values corresponding to the original anchor_obs array
    """
    if enable_similarity:
        assert similarity_thresh > 0.0 and similarity_thresh < 1.0, "When enabling similarity-based step-level group, similarity_thresh should be in (0, 1)"

    # Initialize the result array with placeholder values
    step_group_uids = np.empty(len(anchor_obs), dtype=object)
    
    # Get unique indices
    unique_indices = np.unique(index)

    group_size: List[int] = []
    # Process each unique index
    for idx in unique_indices:
        if not enable_similarity:
            # Get all observations for this index using np.where
            indices = np.where(index == idx)[0]
            obs_group = anchor_obs[indices]
            
            # Create clusters for identical observations
            clusters = defaultdict(list)
            for i, obs in enumerate(obs_group):
                clusters[to_hashable(obs)].append(indices[i])  # Store the original index position
            
            # Assign unique step_group_uid to each cluster
            for obs, original_indices in clusters.items():
                # Generate a UUID for this cluster
                uid = str(uuid.uuid4())
                
                # Assign the same step_group_uid to all elements in this cluster
                group_size.append(len(original_indices))
                for original_idx in original_indices:
                    step_group_uids[original_idx] = uid
        else:
            locs = np.where(index == idx)[0]
            obs_group = anchor_obs[locs]

            # Dynamically maintain clusters: [{rep: str, locs: List[int]} ...]
            clusters: List[Dict[str, Any]] = []

            for obs, loc in zip(obs_group, locs):
                 # Try to place into an existing cluster
                placed = False
                for cluster in clusters:
                    if are_similar(obs, cluster["rep"], similarity_thresh):
                        cluster["locs"].append(loc)
                        placed = True
                        break
                # If no matching cluster, create a new one
                if not placed:
                    clusters.append({"rep": obs, "locs": [loc]})

            # Assign a UUID to each cluster
            for cluster in clusters:
                uid = str(uuid.uuid4())
                group_size.append(len(cluster["locs"]))
                for loc in cluster["locs"]:
                    step_group_uids[loc] = uid

        # Validate that all elements have been assigned a uid
    if None in step_group_uids or np.any(step_group_uids == None):
        missing_indices = np.where(step_group_uids == None)[0]
        raise ValueError(f"Failed to assign UIDs to all observations. Missing at indices: {missing_indices}")

    if summarize:
        summarize_group_size(group_size)
    avg_size = float(np.mean(group_size)) if group_size else 0.0
    nontrivial_steps = sum(s for s in group_size if s >= 2)
    total_steps = sum(group_size)
    nontrivial_ratio = float(nontrivial_steps / total_steps) if total_steps > 0 else 0.0
    print(f"Avg size of step-level group: {avg_size}")
    if return_stats:
        return step_group_uids, {"avg_size": avg_size, "nontrivial_ratio": nontrivial_ratio}
    return step_group_uids


def step_norm_reward(step_rewards: torch.Tensor,
                      response_mask: torch.Tensor,
                      index: np.array,
                      epsilon: float = 1e-6,
                      remove_std: bool = True,
                      shrinkage_tau: float = 0.0,
                      std_floor: float = 0.0,
                      ):
    """
    Compute step-level advantage using mean-std normalization for GiGPO.
    Args:
        step_rewards: `(torch.Tensor)`
            shape: (bs,)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                print(f"id2score: {id2score}")
                print(f"len(id2score[idx]): {len(id2score[idx])}")
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            n_g = len(id2score[index[i]])
            if n_g <= 1:
                scores[i] = 0.0
                continue
            if remove_std:
                adv_i = scores[i] - id2mean[index[i]]
            else:
                denom = torch.clamp(id2std[index[i]], min=std_floor) + epsilon if std_floor > 0.0 else (id2std[index[i]] + epsilon)
                adv_i = (scores[i] - id2mean[index[i]]) / denom
            if shrinkage_tau > 0.0:
                weight_g = float(n_g - 1) / (float(n_g - 1) + float(shrinkage_tau))
                adv_i = adv_i * weight_g
            scores[i] = adv_i
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return step_advantages

