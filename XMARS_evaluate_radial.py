#!/usr/bin/env python3
# Copyright (c) 2024
# Unified Radial evaluation script for TSE Active MRI Acquisition

"""
Evaluate Policies for TSE Active MRI Acquisition (Radial)
=========================================================
Unified evaluation script for comparing baseline and learned policies
using radial k-space sampling and NUFFT reconstruction.

Uses target-max normalization (consistent with test_ma_varnet.py).

Supports:
    - Multiple baseline policies (random, golden_angle, sequential, equispaced)
    - Trained PPO policies
    - MA-VarNet reconstructor (via --ma_varnet_path)
    - Different experiment modes (clean, metal, mar)
    - Cross-domain evaluation (train on clean, test on metal)

Usage:
    # Basic policies with MA-VarNet reconstructor
    python XMARS_evaluate_radial.py --policies random golden_angle \
        --ma_varnet_path <ma_varnet.pt> --csv_path dataset_split_radial.csv

    # PPO with MA-VarNet (full co-trained system)
    python XMARS_evaluate_radial.py --policies ppo \
        --ppo_path <ppo.pt> --ma_varnet_path <ma_varnet.pt>

    # Compare PPO vs baselines
    python XMARS_evaluate_radial.py --policies ppo random equispaced \
        --ppo_path <ppo.pt> --ma_varnet_path <ma_varnet.pt> \
        --compare_policies ppo random
"""

import argparse
import json
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric

from tse_env import TSEEnv
from tse_baselines import (
    Policy,
    RandomPolicy,
    EquispacedPolicy,
    GoldenAnglePolicy,
    SequentialPolicy,
    OneStepGreedyOracle,
    POLICY_REGISTRY,
)
from tse_ppo import PPO, PPOConfig


def compute_raw_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    implant_mask: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute metrics between prediction and target (for raw scores without MAR).

    Uses data_range=1.0 (target-max normalization, consistent with test_ma_varnet.py).

    Args:
        pred: Predicted magnitude image (H, W), normalized by target-max
        target: Target magnitude image (H, W), normalized by target-max
        implant_mask: Optional implant mask (H, W) where 1=implant region to exclude

    Returns:
        Dictionary with 'psnr', 'ssim', 'mse', 'nmse', 'mae', 'l1' metrics
    """
    # Apply implant mask if provided (consistent with TSEEnv)
    if implant_mask is not None and np.sum(implant_mask) > 0:
        valid_mask = (implant_mask == 0).astype(np.float32)

        # Masked MSE/NMSE/MAE
        diff_sq = (pred - target) ** 2
        mse = np.sum(diff_sq * valid_mask) / (np.sum(valid_mask) + 1e-8)
        nmse = np.sum(diff_sq * valid_mask) / (np.sum((target ** 2) * valid_mask) + 1e-8)
        mae = np.sum(np.abs(pred - target) * valid_mask) / (np.sum(valid_mask) + 1e-8)

        # Masked SSIM: compute on valid region only
        # Create masked versions for SSIM
        pred_masked = pred * valid_mask
        target_masked = target * valid_mask
        data_range = 1.0
        ssim = ssim_metric(target_masked, pred_masked, data_range=data_range)

        # Masked PSNR
        psnr = 10 * np.log10(1.0 / (mse + 1e-10)) if mse > 0 else 100.0
    else:
        # No mask - compute on full image
        data_range = 1.0
        mse = np.mean((pred - target) ** 2)
        nmse = np.sum((pred - target) ** 2) / (np.sum(target ** 2) + 1e-8)
        mae = np.mean(np.abs(pred - target))
        ssim = ssim_metric(target, pred, data_range=data_range)
        psnr = psnr_metric(target, pred, data_range=data_range) if mse > 0 else 100.0

    return {'psnr': psnr, 'ssim': ssim, 'mse': mse, 'nmse': nmse, 'mae': mae, 'l1': mae}


def evaluate_policy(
    env: TSEEnv,
    policy: Policy,
    num_episodes: int,
    split: str = 'test',
    collect_patterns: bool = False,
    verbose: bool = False,
    measure_time: bool = False,
    step_by_step: bool = False,
) -> Tuple[Dict[str, np.ndarray], List[Tuple], Optional[List[List[int]]], Optional[Dict[str, np.ndarray]], Optional[Dict[str, any]]]:
    """
    Evaluate a policy on the environment.

    For non-adaptive policies (random, golden_angle, sequential, equispaced),
    uses a fast path that skips intermediate reconstructions and only runs the
    reconstructor once on the final mask.

    Args:
        env: TSE environment
        policy: Policy to evaluate
        num_episodes: Number of episodes to run
        split: 'val' or 'test'
        collect_patterns: Whether to collect sampling patterns
        verbose: Print progress
        measure_time: Whether to measure inference time
        step_by_step: Force step-by-step reconstruction (disables fast path)

    Returns:
        Tuple of (scores, image_ids, sampling_patterns, raw_scores, timing_info)
        - scores: Dict of metric arrays (with MAR if enabled)
        - image_ids: List of (fname, slice_id, dataset_idx) tuples
        - sampling_patterns: List of sampling histories (if collect_patterns=True)
        - raw_scores: Dict of metric arrays without MAR (if MAR is enabled, else None)
        - timing_info: Dict with timing statistics (if measure_time=True, else None)
    """
    if split == 'test':
        env.set_test(reset=True)
    elif split == 'val':
        env.set_val(reset=True)
    else:
        raise ValueError(f"Invalid split: {split}")

    # Detect non-adaptive policies that don't need intermediate reconstructions
    is_non_adaptive = isinstance(policy, (RandomPolicy, GoldenAnglePolicy, SequentialPolicy, EquispacedPolicy))
    if step_by_step:
        is_non_adaptive = False
    if is_non_adaptive and verbose:
        print(f"  Using fast path (non-adaptive policy, 1 reconstruction per episode)")

    score_keys = env.score_keys()
    all_scores = {k: [] for k in score_keys}
    all_img_ids = []
    all_patterns = [] if collect_patterns else None

    # Track raw scores (before MAR) if MAR is enabled
    has_mar = env._use_mar_network and env._mar_network is not None
    all_raw_scores = {k: [] for k in score_keys} if has_mar else None

    # Timing tracking
    episode_times = [] if measure_time else None
    inference_times = [] if measure_time else None  # Time for policy.get_action only
    env_step_times = [] if measure_time else None   # Time for env.step only

    for episode in range(num_episodes):
        if hasattr(policy, 'reset'):
            policy.reset()

        episode_start = time.time() if measure_time else None
        episode_inference_time = 0.0
        episode_env_step_time = 0.0

        obs, meta = env.reset()
        if not obs:
            break

        if verbose and episode % 10 == 0:
            print(f"  Episode {episode}/{num_episodes}")

        # Store (fname, slice_id, dataset_idx) for fast lookup later
        dataset_indices = env.get_current_dataset_indices()
        all_img_ids.append((meta['fname'][0], meta['slice_id'][0], dataset_indices[0]))

        # Record initial scores (with MAR if enabled)
        step_scores = {k: [meta['current_score'][k][0]] for k in score_keys}

        # Record initial raw scores (without MAR) if MAR is enabled
        if has_mar:
            # Compute raw metrics from current reconstruction
            recon = env._current_reconstruction[0]  # (H, W, 2)
            gt = env._current_ground_truth.cpu().numpy()[0]  # (H, W, 2)
            recon_mag = np.sqrt(recon[..., 0]**2 + recon[..., 1]**2)
            gt_mag = np.sqrt(gt[..., 0]**2 + gt[..., 1]**2)
            # Normalize by target-max (consistent with test_ma_varnet.py)
            gt_max = gt_mag.max()
            recon_norm = recon_mag / (gt_max + 1e-8)
            gt_norm = gt_mag / (gt_max + 1e-8)
            # Get implant mask for consistency with TSEEnv
            implant_mask = env._current_implant_masks[0] if env.use_masked_loss else None
            raw_metrics = compute_raw_metrics(recon_norm, gt_norm, implant_mask)
            step_raw_scores = {k: [raw_metrics[k]] for k in score_keys}

        if is_non_adaptive:
            # ============================================================
            # FAST PATH: collect all actions with mask-only updates,
            # then run ONE reconstruction at the end.
            # ============================================================
            mask = env._current_mask.clone()
            episode_actions = []
            num_steps = 0

            for _ in range(env.budget):
                obs_for_policy = {
                    'reconstruction': obs['reconstruction'],  # stale but unused by non-adaptive policies
                    'mask': mask.clone(),
                    'extra_outputs': {},
                }
                if measure_time:
                    t0 = time.time()
                action = policy.get_action(obs_for_policy, deterministic=True)
                if measure_time:
                    episode_inference_time += time.time() - t0

                act = action[0] if isinstance(action, list) else action
                mask[0, act] = 1
                episode_actions.append(action)
                num_steps += 1

            # Apply final mask and do ONE reconstruction
            env._current_mask = mask
            if measure_time:
                t1 = time.time()
            env._current_reconstruction = env._reconstruct_from_mask(
                env._current_k_space, env._current_mask
            )
            final_score = env._compute_score(
                env._current_reconstruction,
                env._current_ground_truth,
                env._current_implant_masks if env.use_masked_loss else None
            )
            if measure_time:
                episode_env_step_time = time.time() - t1
            env._current_score = final_score

            # Fill scores: initial for steps 1..N-1, final for step N
            for k in score_keys:
                step_scores[k].extend([step_scores[k][0]] * (num_steps - 1))
                step_scores[k].append(final_score[k][0])

            # Raw scores (without MAR) for fast path
            if has_mar:
                recon = env._current_reconstruction[0]
                gt = env._current_ground_truth.cpu().numpy()[0]
                recon_mag = np.sqrt(recon[..., 0]**2 + recon[..., 1]**2)
                gt_mag = np.sqrt(gt[..., 0]**2 + gt[..., 1]**2)
                gt_max = gt_mag.max()
                recon_norm = recon_mag / (gt_max + 1e-8)
                gt_norm = gt_mag / (gt_max + 1e-8)
                implant_mask = env._current_implant_masks[0] if env.use_masked_loss else None
                raw_metrics = compute_raw_metrics(recon_norm, gt_norm, implant_mask)
                for k in score_keys:
                    step_raw_scores[k].extend([step_raw_scores[k][0]] * (num_steps - 1))
                    step_raw_scores[k].append(raw_metrics[k])

            # Record sampling history
            if collect_patterns:
                all_patterns.append(episode_actions)

            # Build info dict for compatibility
            info = {'current_score': final_score}

        else:
            # ============================================================
            # STANDARD PATH: step-by-step with reconstruction at each step
            # (required for adaptive policies like PPO)
            # ============================================================
            done = [False]
            while not all(done):
                # Use deterministic=True for reproducible evaluation
                if measure_time:
                    t0 = time.time()
                action = policy.get_action(obs, deterministic=True)
                if measure_time:
                    episode_inference_time += time.time() - t0
                    t1 = time.time()
                obs, reward, done, info = env.step(action)
                if measure_time:
                    episode_env_step_time += time.time() - t1

                # Record scores with MAR
                for k in score_keys:
                    step_scores[k].append(info['current_score'][k][0])

                # Record raw scores without MAR
                if has_mar:
                    recon = env._current_reconstruction[0]
                    gt = env._current_ground_truth.cpu().numpy()[0]
                    recon_mag = np.sqrt(recon[..., 0]**2 + recon[..., 1]**2)
                    gt_mag = np.sqrt(gt[..., 0]**2 + gt[..., 1]**2)
                    # Normalize by target-max (consistent with test_ma_varnet.py)
                    gt_max = gt_mag.max()
                    recon_norm = recon_mag / (gt_max + 1e-8)
                    gt_norm = gt_mag / (gt_max + 1e-8)
                    # Get implant mask for consistency with TSEEnv
                    implant_mask = env._current_implant_masks[0] if env.use_masked_loss else None
                    raw_metrics = compute_raw_metrics(recon_norm, gt_norm, implant_mask)
                    for k in score_keys:
                        step_raw_scores[k].append(raw_metrics[k])

        # Store scores (all steps)
        for k in score_keys:
            all_scores[k].append(step_scores[k])

        # Store raw scores if MAR is enabled
        if has_mar:
            for k in score_keys:
                all_raw_scores[k].append(step_raw_scores[k])

        # Store sampling pattern (standard path only; fast path handles this above)
        if collect_patterns and not is_non_adaptive:
            all_patterns.append(env.get_sampling_history())

        # Record timing for this episode
        if measure_time:
            episode_total_time = time.time() - episode_start
            episode_times.append(episode_total_time)
            inference_times.append(episode_inference_time)
            env_step_times.append(episode_env_step_time)

    # Convert to numpy arrays
    # Pad sequences to same length
    max_len = max(len(s) for s in all_scores['ssim'])
    for k in score_keys:
        padded = []
        for s in all_scores[k]:
            if len(s) < max_len:
                s = s + [s[-1]] * (max_len - len(s))
            padded.append(s)
        all_scores[k] = np.array(padded)

    # Pad raw scores if MAR is enabled
    if has_mar:
        for k in score_keys:
            padded = []
            for s in all_raw_scores[k]:
                if len(s) < max_len:
                    s = s + [s[-1]] * (max_len - len(s))
                padded.append(s)
            all_raw_scores[k] = np.array(padded)

    # Compute timing statistics
    timing_info = None
    if measure_time and episode_times:
        timing_info = {
            'episode_times': np.array(episode_times),
            'inference_times': np.array(inference_times),
            'env_step_times': np.array(env_step_times),
            'mean_episode_time': np.mean(episode_times),
            'std_episode_time': np.std(episode_times),
            'mean_inference_time': np.mean(inference_times),
            'std_inference_time': np.std(inference_times),
            'mean_env_step_time': np.mean(env_step_times),
            'std_env_step_time': np.std(env_step_times),
            'total_episodes': len(episode_times),
        }

    return all_scores, all_img_ids, all_patterns, all_raw_scores, timing_info


def create_policy(
    name: str,
    env: Optional[TSEEnv] = None,
    ppo_path: Optional[str] = None,
    seed: int = 42,
    oracle_num_samples: int = 10,
    **kwargs,
) -> Policy:
    """
    Create a policy by name (radial-compatible policies only).

    Args:
        name: Policy name
        env: Environment (needed for greedy oracle and PPO)
        ppo_path: Path to PPO checkpoint
        seed: Random seed

    Returns:
        Policy instance
    """
    if name == 'ppo':
        if ppo_path is None:
            raise ValueError("PPO requires --ppo_path")

        # Load checkpoint
        checkpoint = torch.load(ppo_path, map_location='cpu', weights_only=False)
        config = checkpoint.get('config', PPOConfig())

        agent = PPO(
            num_actions=env.phase_encode_size,
            input_height=env.recon_height,
            input_width=env.recon_width,
            config=config,
            device='cpu',
        )
        agent.load(ppo_path)
        return agent

    elif name == 'one_step_greedy':
        if env is None:
            raise ValueError("OneStepGreedy requires environment")
        # 0 means test all available lines
        num_samples = None if oracle_num_samples == 0 else oracle_num_samples
        return OneStepGreedyOracle(env, metric='ssim', num_samples=num_samples)

    elif name == 'random':
        return RandomPolicy(seed=seed)

    elif name == 'golden_angle':
        return GoldenAnglePolicy(seed=seed)

    elif name == 'sequential':
        return SequentialPolicy()

    elif name == 'equispaced':
        return EquispacedPolicy(budget=kwargs.get('budget', 18), seed=seed)

    else:
        raise ValueError(f"Unknown policy: {name}")


def plot_score_curves(
    results: Dict[str, Dict[str, np.ndarray]],
    metric: str,
    output_path: str,
    title: Optional[str] = None,
):
    """Plot score curves for all policies."""
    plt.figure(figsize=(12, 6))

    for policy_name, scores in results.items():
        data = scores[metric]
        mean = data.mean(axis=0)
        std = data.std(axis=0)
        steps = np.arange(len(mean))

        plt.plot(steps, mean, label=policy_name, linewidth=2)
        plt.fill_between(steps, mean - std, mean + std, alpha=0.2)

    plt.xlabel('Acquisition Steps', fontsize=12)
    plt.ylabel(metric.upper(), fontsize=12)
    plt.title(title or f'{metric.upper()} vs Acquisition Steps', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_sampling_patterns(
    patterns: Dict[str, List[List[int]]],
    output_path: str,
    num_samples: int = 5,
    selected_indices: Optional[List[int]] = None,
    img_ids: Optional[List[Tuple]] = None,
    num_lines: int = 200,
    total_steps: Optional[int] = None,
):
    """
    Visualize sampling patterns for different policies.

    Args:
        patterns: Dict of policy_name -> list of sampling histories
        output_path: Path to save the figure
        num_samples: Number of samples to show (used if selected_indices is None)
        selected_indices: Optional list of episode indices to show (from compare_policies)
        img_ids: Optional list of (fname, slice_id, dataset_idx) for labeling
        num_lines: Number of spokes (radial k-space)
        total_steps: Total number of acquisition steps (initial_lines + budget). If None, inferred from data.
    """
    num_policies = len(patterns)

    # Determine which episodes to show
    if selected_indices is not None:
        indices_to_show = selected_indices[:num_samples]
    else:
        # Default: first num_samples episodes
        first_policy_patterns = next(iter(patterns.values()))
        indices_to_show = list(range(min(num_samples, len(first_policy_patterns))))

    actual_num_samples = len(indices_to_show)

    # Determine total_steps from data if not provided
    if total_steps is None:
        # Infer from the first pattern's history length
        first_policy_patterns = next(iter(patterns.values()))
        if indices_to_show and indices_to_show[0] < len(first_policy_patterns):
            history = first_policy_patterns[indices_to_show[0]]
            if isinstance(history[0], list):
                total_steps = sum(len(step) if isinstance(step, list) else 1 for step in history)
            else:
                total_steps = len(history)
        else:
            total_steps = 50  # Fallback default

    fig, axes = plt.subplots(num_policies, actual_num_samples, figsize=(15, 3 * num_policies))
    if num_policies == 1:
        axes = axes.reshape(1, -1)
    if actual_num_samples == 1:
        axes = axes.reshape(-1, 1)

    for i, (policy_name, policy_patterns) in enumerate(patterns.items()):
        for j, episode_idx in enumerate(indices_to_show):
            ax = axes[i, j]

            if episode_idx >= len(policy_patterns):
                ax.set_visible(False)
                continue

            # Flatten sampling history to get order of acquisition
            history = policy_patterns[episode_idx]
            if isinstance(history[0], list):
                order = []
                for step in history:
                    if isinstance(step, list):
                        order.extend(step)
                    else:
                        order.append(step)
            else:
                order = history

            # Create heatmap with dynamic y-axis based on total_steps
            pattern_img = np.zeros((total_steps, num_lines))
            for t, line_idx in enumerate(order):
                if isinstance(line_idx, (int, np.integer)) and 0 <= line_idx < num_lines:
                    if t < total_steps:
                        pattern_img[t, line_idx] = t + 1

            ax.imshow(pattern_img, aspect='auto', cmap='viridis')

            # Create title with slice info if available
            if img_ids is not None and episode_idx < len(img_ids):
                fname, slice_id, _ = img_ids[episode_idx]
                short_fname = fname.split('/')[-1][:15] if '/' in fname else fname[:15]
                title = f'{policy_name}\n{short_fname} s{slice_id}'
            else:
                title = f'{policy_name} - Sample {j+1}'
            ax.set_title(title, fontsize=9)
            ax.set_xlabel('Spoke Index')
            ax.set_ylabel('Step')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def create_summary_table(
    results: Dict[str, Dict[str, np.ndarray]],
    output_path: str,
    raw_results: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
):
    """
    Create summary table(s) of final scores.

    Args:
        results: Dict of {policy_name: {metric: scores_array}} - with MAR if enabled
        output_path: Path to save the main summary CSV
        raw_results: Optional dict of raw scores (without MAR) for each policy

    Returns:
        Tuple of (df_mar, df_raw) - raw dataframe is None if raw_results not provided
    """
    # Create MAR/main results table
    rows = []
    for policy_name, scores in results.items():
        row = {'Policy': policy_name}
        for metric in scores:
            final = scores[metric][:, -1]
            row[f'{metric}_mean'] = final.mean()
            row[f'{metric}_std'] = final.std()
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values('ssim_mean', ascending=False)
    df.to_csv(output_path, index=False)

    # Create raw results table if raw_results provided
    df_raw = None
    if raw_results is not None:
        raw_rows = []
        for policy_name, scores in raw_results.items():
            if scores is not None:
                row = {'Policy': policy_name}
                for metric in scores:
                    final = scores[metric][:, -1]
                    row[f'{metric}_mean'] = final.mean()
                    row[f'{metric}_std'] = final.std()
                raw_rows.append(row)

        if raw_rows:
            df_raw = pd.DataFrame(raw_rows)
            df_raw = df_raw.sort_values('ssim_mean', ascending=False)
            # Save raw results with _raw suffix
            raw_output_path = output_path.replace('.csv', '_raw.csv')
            df_raw.to_csv(raw_output_path, index=False)

    return df, df_raw


def find_best_difference_slices_from_results(
    results: Dict[str, Dict[str, np.ndarray]],
    img_ids: List[Tuple[str, int, int]],
    policy_a_name: str,
    policy_b_name: str,
    num_examples: int,
    metric: str = 'ssim',
) -> List[Tuple[int, float, Tuple[str, int, int]]]:
    """
    Find slices where policy_a outperforms policy_b the most using cached results.

    This is much faster than re-running policies since it uses already-computed scores.

    Args:
        results: Dictionary of {policy_name: {metric: scores_array}}
        img_ids: List of (fname, slice_id, dataset_idx) tuples for each episode
        policy_a_name: First policy (expected to be better)
        policy_b_name: Second policy (baseline)
        num_examples: Number of top slices to return
        metric: Metric to use for comparison ('ssim', 'psnr', 'mse', 'nmse')

    Returns:
        List of (episode_idx, delta, (fname, slice_id, dataset_idx)) sorted by "A is better"
    """
    # Get final scores for both policies
    scores_a = results[policy_a_name][metric][:, -1]
    scores_b = results[policy_b_name][metric][:, -1]

    # Compute raw delta (A - B)
    delta = scores_a - scores_b

    # For sorting: higher is better for ssim/psnr, lower is better for mse/nmse
    # We want to find slices where A beats B the most
    if metric in ['mse', 'nmse']:
        # For error metrics, A beats B when delta is negative (A has lower error)
        # Sort ascending (most negative first)
        sorted_indices = np.argsort(delta)
    else:
        # For ssim/psnr, A beats B when delta is positive
        # Sort descending (most positive first)
        sorted_indices = np.argsort(delta)[::-1]

    # Build result list
    top_slices = []
    for rank, idx in enumerate(sorted_indices[:num_examples]):
        top_slices.append((idx, delta[idx], img_ids[idx]))

    print(f"\nTop {num_examples} slices where {policy_a_name} beats {policy_b_name} (by {metric.upper()}):")
    for rank, (idx, d, (fname, slice_id, dataset_idx)) in enumerate(top_slices):
        delta_str = f"+{d:.4f}" if d >= 0 else f"{d:.4f}"
        print(f"  {rank + 1}. Episode {idx} ({fname}, slice {slice_id}, idx={dataset_idx}): Δ{metric.upper()} = {delta_str}")

    return top_slices


def plot_example_results(
    env: TSEEnv,
    policies: Dict[str, Policy],
    output_path: str,
    num_examples: int = 3,
    selected_slices: Optional[List[Tuple]] = None,
    compare_info: Optional[Tuple[str, str]] = None,
    split: str = 'test',
):
    """
    Plot example reconstructions and sampling patterns for each policy.

    Creates one figure per example with:
    - Row per policy
    - Columns: mask, fully-sampled metal, initial recon, [raw recon, MAR recon | recon], GT, error map

    Saves as separate high-resolution images for each example.
    """
    num_policies = len(policies)
    policy_names = list(policies.keys())

    # Check if MAR network is available
    has_mar = env._use_mar_network and env._mar_network is not None

    # Get output directory and base name
    output_dir = os.path.dirname(output_path)
    base_name = os.path.splitext(os.path.basename(output_path))[0]

    # Determine how many examples to plot
    if selected_slices is not None:
        num_to_plot = min(num_examples, len(selected_slices))
    else:
        num_to_plot = num_examples
        env.set_test(reset=True)

    for ex_idx in range(num_to_plot):
        # Get slice data
        if selected_slices is not None:
            episode_idx, delta_ssim, (fname, slice_id, dataset_idx) = selected_slices[ex_idx]
            obs_init, meta = env.load_by_dataset_index(dataset_idx, split=split)
        else:
            obs_init, meta = env.reset()
            if not obs_init:
                break
            delta_ssim = None

        # Store k-space and ground truth for replaying with each policy
        ground_truth = env._current_ground_truth.cpu().numpy()
        kspace_backup = [k.copy() for k in env._current_k_space]

        gt_mag = np.sqrt(ground_truth[0, ..., 0]**2 + ground_truth[0, ..., 1]**2)
        gt_max = gt_mag.max()
        gt_norm = gt_mag / (gt_max + 1e-8)

        # Compute fully-sampled metal image (NUFFT adjoint, no learned network)
        full_mask = torch.ones(1, env.phase_encode_size)
        full_recon = env._reconstruct_radial(kspace_backup, full_mask)
        full_mag = np.sqrt(full_recon[0, ..., 0]**2 + full_recon[0, ..., 1]**2)
        full_norm = full_mag / (gt_max + 1e-8)

        # Compute initial reconstruction (ACS spokes only, NUFFT adjoint)
        init_mask = env._create_initial_mask(1)
        init_recon = env._reconstruct_radial(kspace_backup, init_mask)
        init_mag = np.sqrt(init_recon[0, ..., 0]**2 + init_recon[0, ..., 1]**2)
        init_norm = init_mag / (gt_max + 1e-8)

        # Create figure for this example
        # 7 columns if MAR: mask, full metal, initial, raw, MAR, GT, error
        # 6 columns otherwise: mask, full metal, initial, recon, GT, error
        num_cols = 7 if has_mar else 6
        fig, axes = plt.subplots(
            num_policies, num_cols,
            figsize=(4 * num_cols, 4.5 * num_policies),
            gridspec_kw={'width_ratios': [1] * num_cols, 'wspace': 0.05, 'hspace': 0.15}
        )
        if num_policies == 1:
            axes = axes.reshape(1, -1)

        # Create title
        if selected_slices is not None and compare_info is not None:
            policy_a_name, policy_b_name, compare_metric = compare_info
            rank_ordinal = ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th'][ex_idx] if ex_idx < 10 else f'{ex_idx + 1}th'
            delta_str = f"+{delta_ssim:.4f}" if delta_ssim >= 0 else f"{delta_ssim:.4f}"
            title = f'{rank_ordinal} Largest Diff ({policy_a_name} > {policy_b_name}, Δ{compare_metric.upper()}: {delta_str}): {meta["fname"][0]} (slice {meta["slice_id"][0]})'
        else:
            title = f'Example {ex_idx + 1}: {meta["fname"][0]} (slice {meta["slice_id"][0]})'

        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)

        for pol_idx, policy_name in enumerate(policy_names):
            policy = policies[policy_name]

            # Reset environment to same image state
            env._current_k_space = [k.copy() for k in kspace_backup]
            env._current_ground_truth = torch.from_numpy(ground_truth)
            env._current_mask = env._create_initial_mask(1)
            env._current_reconstruction = env._reconstruct_from_mask(
                env._current_k_space, env._current_mask
            )
            env._steps_since_reset = 0
            env._did_reset = True

            if hasattr(policy, 'reset'):
                policy.reset()

            obs = {
                'reconstruction': torch.from_numpy(env._current_reconstruction),
                'mask': env._current_mask.clone(),
                'extra_outputs': {},
            }

            # Run episode
            done = [False]
            while not done[0]:
                action = policy.get_action(obs, deterministic=True)
                obs, reward, done, info = env.step(action)

            # Get final reconstruction and mask
            final_recon_raw = env._current_reconstruction
            final_mask = env._current_mask.cpu().numpy()[0]

            # Compute raw magnitude, normalize by target-max
            raw_mag = np.sqrt(final_recon_raw[0, ..., 0]**2 + final_recon_raw[0, ..., 1]**2)
            raw_norm = raw_mag / (gt_max + 1e-8)

            # Compute raw metrics (before MAR)
            raw_metrics = compute_raw_metrics(raw_norm, gt_norm)

            # Apply MAR if available
            if has_mar:
                mar_recon = env._apply_mar_network(final_recon_raw)
                mar_mag = np.sqrt(mar_recon[0, ..., 0]**2 + mar_recon[0, ..., 1]**2)
                mar_norm = mar_mag / (gt_max + 1e-8)
                display_recon = mar_norm
            else:
                display_recon = raw_norm

            diff = np.abs(gt_norm - display_recon)
            diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)

            col_idx = 0

            # Column: Sampling mask
            ax = axes[pol_idx, col_idx]
            mask_display = final_mask.reshape(1, -1).repeat(40, axis=0)
            ax.imshow(mask_display, cmap='gray', aspect='auto')
            ax.set_title(f'Sampling Mask\n({int(final_mask.sum())}/{len(final_mask)} spokes)',
                         fontsize=12, fontweight='bold')
            ax.set_ylabel(policy_name, fontsize=14, fontweight='bold')
            ax.set_xticks([0, len(final_mask)//2, len(final_mask)-1])
            ax.set_xticklabels(['0', str(len(final_mask)//2), str(len(final_mask)-1)])
            ax.set_yticks([])
            col_idx += 1

            # Column: Fully-sampled metal image
            ax = axes[pol_idx, col_idx]
            ax.imshow(full_norm, cmap='gray', aspect='equal', vmin=0, vmax=1)
            ax.set_title('Fully-Sampled Metal', fontsize=12, fontweight='bold')
            ax.axis('off')
            col_idx += 1

            # Column: Initial reconstruction (ACS only)
            ax = axes[pol_idx, col_idx]
            ax.imshow(init_norm, cmap='gray', aspect='equal', vmin=0, vmax=1)
            ax.set_title(f'Initial Recon\n({int(init_mask.sum().item())} spokes)',
                         fontsize=12, fontweight='bold')
            ax.axis('off')
            col_idx += 1

            if has_mar:
                # Column: Raw Reconstruction (no MAR)
                ax = axes[pol_idx, col_idx]
                ax.imshow(raw_norm, cmap='gray', aspect='equal', vmin=0, vmax=1)
                ax.set_title(f'Raw (No MAR)\nSSIM: {raw_metrics["ssim"]:.4f}',
                             fontsize=12, fontweight='bold')
                ax.axis('off')
                col_idx += 1

                # Column: MAR Reconstruction
                ax = axes[pol_idx, col_idx]
                ax.imshow(mar_norm, cmap='gray', aspect='equal', vmin=0, vmax=1)
                ax.set_title(f'MAR Corrected\nSSIM: {info["current_score"]["ssim"][0]:.4f}',
                             fontsize=12, fontweight='bold')
                ax.axis('off')
                col_idx += 1
            else:
                # Column: Reconstruction (no MAR available)
                ax = axes[pol_idx, col_idx]
                ax.imshow(raw_norm, cmap='gray', aspect='equal', vmin=0, vmax=1)
                ax.set_title(f'Reconstruction\nSSIM: {info["current_score"]["ssim"][0]:.4f}',
                             fontsize=12, fontweight='bold')
                ax.axis('off')
                col_idx += 1

            # Column: Ground truth
            ax = axes[pol_idx, col_idx]
            ax.imshow(gt_norm, cmap='gray', aspect='equal', vmin=0, vmax=1)
            ax.set_title('Ground Truth', fontsize=12, fontweight='bold')
            ax.axis('off')
            col_idx += 1

            # Column: Error map
            ax = axes[pol_idx, col_idx]
            im = ax.imshow(diff_norm, cmap='gray', aspect='equal', vmin=0, vmax=1)
            ax.set_title(f'Error Map\nMSE: {info["current_score"]["mse"][0]:.6f}',
                         fontsize=12, fontweight='bold')
            ax.axis('off')
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=10)

        example_path = os.path.join(output_dir, f'{base_name}_ex{ex_idx + 1}.png')
        plt.savefig(example_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Example {ex_idx + 1} saved to: {example_path}")

    print(f"All {num_examples} example results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate policies for TSE Active MRI (Radial)')

    # Environment
    parser.add_argument('--csv_path', type=str,
                        default='dataset_split_radial.csv')
    parser.add_argument('--mode', type=str, default='clean',
                        choices=['clean', 'metal', 'mar'])
    parser.add_argument('--budget', type=int, default=42)
    parser.add_argument('--initial_lines', type=int, default=8)
    parser.add_argument('--num_edge_slices', type=int, default=2,
                        help='Number of edge slices to skip per subject')
    parser.add_argument('--split', type=str, default='test',
                        choices=['val', 'test'])
    parser.add_argument('--use_masked_loss', action='store_true', default=True,
                        help='Exclude implant regions when computing metrics (default: True)')
    parser.add_argument('--no_masked_loss', action='store_false', dest='use_masked_loss',
                        help='Disable masked loss (include implant regions in metrics)')

    # Reconstructor (only one should be provided)
    parser.add_argument('--ma_varnet_path', type=str, default=None,
                        help='Path to pre-trained MA-VarNet checkpoint for reconstruction')
    parser.add_argument('--e2e_varnet_path', type=str, default=None,
                        help='Path to pre-trained E2E-VarNet checkpoint for reconstruction')
    parser.add_argument('--fi_varnet_path', type=str, default=None,
                        help='Path to pre-trained FI-VarNet checkpoint for reconstruction')
    # Policies
    parser.add_argument('--policies', type=str, nargs='+',
                        default=['all_baselines'],
                        help='Policies to evaluate. Use "all_baselines" for all baseline policies.')
    parser.add_argument('--ppo_path', type=str, default=None,
                        help='Path to PPO checkpoint')

    # Evaluation
    parser.add_argument('--num_episodes', type=int, default=50)
    parser.add_argument('--collect_patterns', action='store_true',
                        help='Collect sampling patterns for visualization')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device for reconstruction (default: cuda)')

    # Output
    parser.add_argument('--output_dir', type=str, default='./eval_results')
    parser.add_argument('--exp_name', type=str, default=None)

    # Visualization
    parser.add_argument('--plot_curves', action='store_true',
                        help='Plot metric vs acquisition step curves')
    parser.add_argument('--plot_examples', action='store_true', default=True,
                        help='Plot example reconstructions for visual comparison (default: True)')
    parser.add_argument('--no_plot_examples', action='store_false', dest='plot_examples',
                        help='Disable example reconstruction plots')
    parser.add_argument('--num_examples', type=int, default=3,
                        help='Number of examples to plot (requires --plot_examples)')
    parser.add_argument('--compare_policies', type=str, nargs=2, default=None,
                        metavar=('POLICY_A', 'POLICY_B'),
                        help='Select slices where POLICY_A outperforms POLICY_B the most (requires --plot_examples)')
    parser.add_argument('--compare_metric', type=str, default='ssim',
                        choices=['ssim', 'psnr', 'mse', 'nmse'],
                        help='Metric to use for selecting best difference slices (default: ssim)')

    args = parser.parse_args()

    # Determine which policies to evaluate
    policy_names = []
    for policy in args.policies:
        if policy == 'all_baselines':
            # Expand 'all_baselines' to radial-compatible baseline names
            policy_names.extend(['random', 'golden_angle', 'sequential', 'equispaced'])
        else:
            # Keep other policies (e.g., 'ppo')
            policy_names.append(policy)

    # Create output directory
    if args.exp_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.exp_name = f'eval_radial_{args.mode}_{args.split}_{timestamp}'

    output_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    print("=" * 60)
    print("TSE Active MRI Acquisition - Radial Policy Evaluation")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Split: {args.split}")
    print(f"Budget: {args.budget} spokes")
    print(f"Episodes: {args.num_episodes}")
    print(f"Policies: {policy_names}")
    print(f"Masked Loss: {args.use_masked_loss}")
    if args.ma_varnet_path:
        print(f"Reconstructor: MA-VarNet ({args.ma_varnet_path})")
    else:
        print(f"Reconstructor: NUFFT (no learned model)")
    print(f"Output: {output_dir}")
    print("=" * 60)

    # Create environment with radial sampling
    print("\nCreating radial environment...")
    env = TSEEnv(
        csv_path=args.csv_path,
        mode=args.mode,
        num_parallel_episodes=1,
        budget=args.budget,
        seed=args.seed,
        initial_num_lines=args.initial_lines,
        device=args.device,
        use_masked_loss=args.use_masked_loss,
        num_edge_slices=args.num_edge_slices,
        data_type='radial',
        ma_varnet_path=args.ma_varnet_path,
        e2e_varnet_path=args.e2e_varnet_path,
        fi_varnet_path=args.fi_varnet_path,
    )

    print(f"Radial config: {env.num_spokes} spokes, {env.num_samples} samples/spoke")
    print(f"Reconstruction shape: {env.recon_height} x {env.recon_width}")
    print(f"Action space (phase_encode_size): {env.phase_encode_size}")
    if args.use_masked_loss:
        print(f"Masked loss: ENABLED (implant regions excluded from metrics)")

    # Evaluate each policy
    results = {}
    raw_results = {}  # Raw scores without MAR
    patterns = {}
    timing_results = {}  # Timing info for each policy
    all_img_ids = None  # Store img_ids from first policy (same for all since same eval order)
    has_mar = env._use_mar_network and env._mar_network is not None

    for policy_name in policy_names:
        print(f"\nEvaluating {policy_name}...")

        policy = create_policy(
            policy_name,
            env=env,
            ppo_path=args.ppo_path,
            seed=args.seed,
            budget=args.budget,
        )

        scores, img_ids, policy_patterns, raw_scores, timing_info = evaluate_policy(
            env,
            policy,
            num_episodes=args.num_episodes,
            split=args.split,
            collect_patterns=args.collect_patterns,
            verbose=True,
        )

        results[policy_name] = scores
        raw_results[policy_name] = raw_scores  # Will be None if MAR not enabled

        # Store timing info
        if timing_info is not None:
            timing_results[policy_name] = timing_info

        # Store img_ids from first policy (all policies evaluate same slices in same order)
        if all_img_ids is None:
            all_img_ids = img_ids

        if policy_patterns:
            patterns[policy_name] = policy_patterns

        # Print summary
        final_ssim = scores['ssim'][:, -1]
        final_psnr = scores['psnr'][:, -1]
        if has_mar:
            print(f"  Final SSIM (with MAR): {final_ssim.mean():.4f} +/- {final_ssim.std():.4f}")
            print(f"  Final PSNR (with MAR): {final_psnr.mean():.2f} +/- {final_psnr.std():.2f}")
            if raw_scores is not None:
                raw_final_ssim = raw_scores['ssim'][:, -1]
                raw_final_psnr = raw_scores['psnr'][:, -1]
                print(f"  Final SSIM (raw, no MAR): {raw_final_ssim.mean():.4f} +/- {raw_final_ssim.std():.4f}")
                print(f"  Final PSNR (raw, no MAR): {raw_final_psnr.mean():.2f} +/- {raw_final_psnr.std():.2f}")
        else:
            print(f"  Final SSIM: {final_ssim.mean():.4f} +/- {final_ssim.std():.4f}")
            print(f"  Final PSNR: {final_psnr.mean():.2f} +/- {final_psnr.std():.2f}")

        # Print timing info for this policy
        if policy_name in timing_results:
            ti = timing_results[policy_name]
            print(f"  Inference time per slice: {ti['mean_inference_time']*1000:.2f} +/- {ti['std_inference_time']*1000:.2f} ms")

    # Generate outputs
    print("\nGenerating outputs...")

    # Score curves (opt-in)
    if args.plot_curves:
        for metric in ['ssim', 'psnr', 'nmse']:
            plot_score_curves(
                results, metric,
                os.path.join(output_dir, f'curves_{metric}.png'),
                title=f'{args.mode.upper()} Mode (Radial) - {metric.upper()} vs Steps'
            )

    # Summary table(s)
    # Pass raw_results only if MAR is enabled (otherwise all values are None)
    raw_results_to_pass = raw_results if has_mar else None
    summary_df, summary_df_raw = create_summary_table(
        results,
        os.path.join(output_dir, 'summary.csv'),
        raw_results=raw_results_to_pass,
    )
    print("\nResults Summary (with MAR):" if has_mar else "\nResults Summary:")
    print(summary_df.to_string(index=False))

    if summary_df_raw is not None:
        print("\nResults Summary (raw, no MAR):")
        print(summary_df_raw.to_string(index=False))

    # Compute selected_slices if compare_policies is specified
    selected_slices = None
    compare_info = None
    if args.compare_policies:
        policy_a_name, policy_b_name = args.compare_policies

        # Validate that both policies are in the evaluated list
        if policy_a_name not in policy_names:
            print(f"Warning: {policy_a_name} not in --policies, cannot compare")
        elif policy_b_name not in policy_names:
            print(f"Warning: {policy_b_name} not in --policies, cannot compare")
        else:
            # Find slices with largest difference using cached results (fast!)
            selected_slices = find_best_difference_slices_from_results(
                results=results,
                img_ids=all_img_ids,
                policy_a_name=policy_a_name,
                policy_b_name=policy_b_name,
                num_examples=args.num_examples,
                metric=args.compare_metric,
            )
            compare_info = (policy_a_name, policy_b_name, args.compare_metric)

    # Sampling patterns
    if patterns:
        plot_sampling_patterns(
            patterns,
            os.path.join(output_dir, 'sampling_patterns.png'),
            num_samples=5,
            num_lines=env.phase_encode_size,
            total_steps=args.initial_lines + args.budget,
        )

    # Example visualizations
    if args.plot_examples:
        print("\nGenerating example visualizations...")
        # Recreate policies dict for plotting
        policies_dict = {}
        for policy_name in policy_names:
            policies_dict[policy_name] = create_policy(
                policy_name,
                env=env,
                ppo_path=args.ppo_path,
                seed=args.seed,
                budget=args.budget,
            )

        plot_example_results(
            env=env,
            policies=policies_dict,
            output_path=os.path.join(output_dir, 'example_results.png'),
            num_examples=args.num_examples,
            selected_slices=selected_slices,
            compare_info=compare_info,
            split=args.split,
        )

    # Save metric arrays (with MAR if enabled)
    for policy_name, scores in results.items():
        for metric, data in scores.items():
            np.save(
                os.path.join(output_dir, f'{policy_name}_{metric}.npy'),
                data
            )

    # Save raw metric arrays (without MAR) if available
    if has_mar:
        for policy_name, raw_scores in raw_results.items():
            if raw_scores is not None:
                for metric, data in raw_scores.items():
                    np.save(
                        os.path.join(output_dir, f'{policy_name}_{metric}_raw.npy'),
                        data
                    )

    # Save img_ids for future reference
    if all_img_ids:
        with open(os.path.join(output_dir, 'img_ids.json'), 'w') as f:
            json.dump(all_img_ids, f, indent=2)

    # Print and save timing results
    if timing_results:
        print("\n" + "=" * 60)
        print("Timing Results (per slice)")
        print("=" * 60)
        timing_summary = {}
        for policy_name, timing_info in timing_results.items():
            print(f"\n{policy_name}:")
            print(f"  Total episode time:    {timing_info['mean_episode_time']*1000:.2f} +/- {timing_info['std_episode_time']*1000:.2f} ms")
            print(f"  Policy inference time: {timing_info['mean_inference_time']*1000:.2f} +/- {timing_info['std_inference_time']*1000:.2f} ms")
            print(f"  Env step time:         {timing_info['mean_env_step_time']*1000:.2f} +/- {timing_info['std_env_step_time']*1000:.2f} ms")
            print(f"  Number of episodes:    {timing_info['total_episodes']}")
            # Store summary for JSON (convert numpy arrays to lists)
            timing_summary[policy_name] = {
                'mean_episode_time_ms': timing_info['mean_episode_time'] * 1000,
                'std_episode_time_ms': timing_info['std_episode_time'] * 1000,
                'mean_inference_time_ms': timing_info['mean_inference_time'] * 1000,
                'std_inference_time_ms': timing_info['std_inference_time'] * 1000,
                'mean_env_step_time_ms': timing_info['mean_env_step_time'] * 1000,
                'std_env_step_time_ms': timing_info['std_env_step_time'] * 1000,
                'total_episodes': timing_info['total_episodes'],
                'episode_times_ms': (timing_info['episode_times'] * 1000).tolist(),
                'inference_times_ms': (timing_info['inference_times'] * 1000).tolist(),
                'env_step_times_ms': (timing_info['env_step_times'] * 1000).tolist(),
            }
        # Save timing results to JSON
        with open(os.path.join(output_dir, 'timing_results.json'), 'w') as f:
            json.dump(timing_summary, f, indent=2)
        print(f"\nTiming results saved to: {os.path.join(output_dir, 'timing_results.json')}")

    print(f"\nResults saved to: {output_dir}")
    if has_mar:
        print("  - summary.csv (with MAR)")
        print("  - summary_raw.csv (without MAR)")
    print("=" * 60)


if __name__ == '__main__':
    main()
