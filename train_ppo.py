# Copyright (c) 2024
# PPO Training Script for TSE Active MRI Acquisition

"""
PPO Training Script
===================
Train PPO agent for active MRI k-space acquisition on TSE data.

Usage:
    # Clean mode (baseline)
    python train_ppo.py --mode clean --initial_lines 8 --budget 42

    # MAR mode (metal artifact reduction)
    python train_ppo.py --mode mar --initial_lines 8 --budget 42 --use_masked_loss

    # With custom hyperparameters
    python train_ppo.py --mode clean --lr 3e-4 --rollout_length 256 --num_epochs 4
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if hasattr(obj, 'item'):
            return obj.item()
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        return super().default(obj)

import numpy as np
import torch
import torch.nn.functional as F

from tse_env import TSEEnv
from tse_ppo import PPO, PPOConfig


def parse_args():
    parser = argparse.ArgumentParser(description='Train PPO for TSE MRI acquisition')

    # Data and environment (matching train_ddqn.py)
    parser.add_argument('--csv_path', type=str,
                        default='dataset_split.csv',
                        help='Path to dataset CSV')
    parser.add_argument('--mode', type=str, default='clean',
                        choices=['clean', 'metal', 'mar'],
                        help='Experiment mode')
    parser.add_argument('--data_type', type=str, default='cartesian',
                        choices=['cartesian', 'radial'],
                        help='K-space data type: cartesian (default) or radial. '
                             'Use dataset_split.csv for cartesian, dataset_split_radial.csv for radial.')
    parser.add_argument('--budget', type=int, default=42,
                        help='Number of acquisition steps per episode')
    parser.add_argument('--initial_lines', type=int, default=8,
                        help='Number of initial center lines/spokes')
    parser.add_argument('--num_edge_slices', type=int, default=2,
                        help='Number of edge slices to skip per subject')
    parser.add_argument('--use_masked_loss', action='store_true', default=True,
                        help='Exclude implant regions when computing metrics (default: True)')
    parser.add_argument('--no_masked_loss', action='store_false', dest='use_masked_loss',
                        help='Disable masked loss (include implant regions in metrics)')
    parser.add_argument('--normalize_score', action='store_true', default=True,
                        help='Normalize images to [0,1] before computing metrics (default: True)')
    parser.add_argument('--no_normalize_score', action='store_false', dest='normalize_score',
                        help='Disable score normalization (use raw values)')

    # Reward configuration
    parser.add_argument('--reward_metric', type=str, default='ssim',
                        choices=['ssim', 'psnr', 'mse', 'nmse', 'combined_ssim_nmse'],
                        help='Metric used for reward and best model selection (default: ssim)')
    parser.add_argument('--reward_scale', type=float, default=None,
                        help='Reward scaling factor (auto-set based on metric if not provided)')
    parser.add_argument('--use_auc_for_best', action='store_true',
                        help='Use AUC (sum across steps) for best model selection instead of final score')

    # PPO hyperparameters
    parser.add_argument('--learning_rate', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor')
    parser.add_argument('--gae_lambda', type=float, default=0.95,
                        help='GAE lambda')
    parser.add_argument('--clip_epsilon', type=float, default=0.2,
                        help='PPO clip epsilon')
    parser.add_argument('--value_coef', type=float, default=0.5,
                        help='Value loss coefficient')
    parser.add_argument('--entropy_coef', type=float, default=0.01,
                        help='Entropy bonus coefficient')
    parser.add_argument('--rollout_length', type=int, default=256,
                        help='Rollout length before PPO update')
    parser.add_argument('--num_epochs', type=int, default=4,
                        help='PPO epochs per update')
    parser.add_argument('--num_minibatches', type=int, default=4,
                        help='Number of minibatches per epoch')

    # Network architecture
    parser.add_argument('--hidden_size', type=int, default=256,
                        help='Hidden layer size')
    parser.add_argument('--num_hidden_layers', type=int, default=3,
                        help='Number of hidden layers')
    parser.add_argument('--encoder_type', type=str, default='cnn',
                        choices=['cnn', 'vit'],
                        help='Encoder type: cnn (default) or vit')

    # ViT-specific parameters (only used if encoder_type=vit)
    parser.add_argument('--vit_patch_size', type=int, default=16,
                        help='ViT patch size (default: 16)')
    parser.add_argument('--vit_embed_dim', type=int, default=256,
                        help='ViT embedding dimension (default: 256)')
    parser.add_argument('--vit_num_heads', type=int, default=8,
                        help='ViT number of attention heads (default: 8)')
    parser.add_argument('--vit_num_layers', type=int, default=4,
                        help='ViT number of transformer layers (default: 4)')
    parser.add_argument('--vit_mlp_ratio', type=float, default=4.0,
                        help='ViT MLP hidden dimension ratio (default: 4.0)')
    parser.add_argument('--vit_dropout', type=float, default=0.1,
                        help='ViT dropout rate (default: 0.1)')

    # Training
    parser.add_argument('--total_timesteps', type=int, default=500000,
                        help='Total training timesteps')
    parser.add_argument('--num_val_episodes', type=int, default=20,
                        help='Number of validation episodes')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')

    # Logging and saving (matching train_ddqn.py style)
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Log every N updates')
    parser.add_argument('--val_freq', type=int, default=50,
                        help='Validate every N updates')
    parser.add_argument('--save_freq', type=int, default=100,
                        help='Save checkpoint every N updates')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Base output directory')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name (auto-generated if not provided)')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Path to checkpoint to resume training from')
    parser.add_argument('--finetune_from', type=str, default=None,
                        help='Path to checkpoint to fine-tune from (loads weights only, resets step count)')

    # Behavior Cloning pre-training
    parser.add_argument('--bc_pretrain_path', type=str, default=None,
                        help='Path to BC pre-trained model to initialize from')

    # MAR network
    parser.add_argument('--mar_network_path', type=str, default=None,
                        help='Path to pre-trained MAR U-Net checkpoint (for metal/mar modes)')
    parser.add_argument('--trainable_mar', action='store_true',
                        help='Enable end-to-end training: MAR network is updated during PPO training')
    parser.add_argument('--mar_lr', type=float, default=1e-5,
                        help='Learning rate for MAR network (only used with --trainable_mar)')

    # MA-VarNet reconstructor
    parser.add_argument('--ma_varnet_path', type=str, default=None,
                        help='Path to pre-trained MA-VarNet checkpoint (replaces simple recon + MAR)')
    parser.add_argument('--trainable_ma_varnet', action='store_true',
                        help='Enable MA-VarNet co-training during RL (PostUNet only by default)')
    parser.add_argument('--unfreeze_varnet_backbone', action='store_true',
                        help='Also unfreeze the VarNet backbone during co-training (default: only PostUNet)')
    parser.add_argument('--ma_varnet_lr', type=float, default=1e-5,
                        help='Learning rate for MA-VarNet co-training')
    parser.add_argument('--ma_varnet_cotrain_freq', type=int, default=5,
                        help='Co-train MA-VarNet every N PPO updates')
    parser.add_argument('--ma_varnet_replay_size', type=int, default=256,
                        help='Replay buffer capacity for MA-VarNet co-training')

    return parser.parse_args()


class MAVarNetReplayBuffer:
    """Replay buffer for MA-VarNet co-training during RL."""

    def __init__(self, max_size: int = 256):
        self.max_size = max_size
        self.buffer: List = []
        self.position = 0

    def add(self, kspace: np.ndarray, mask: torch.Tensor,
            implant_mask, target: torch.Tensor):
        """Store an episode's data for co-training."""
        entry = (
            kspace.copy(),
            mask.cpu().clone(),
            implant_mask.copy() if implant_mask is not None else None,
            target.cpu().clone(),
        )
        if len(self.buffer) < self.max_size:
            self.buffer.append(entry)
        else:
            self.buffer[self.position] = entry
        self.position = (self.position + 1) % self.max_size

    def sample(self, batch_size: int):
        """Sample a batch for co-training."""
        indices = np.random.choice(
            len(self.buffer), size=min(batch_size, len(self.buffer)), replace=False
        )
        batch = [self.buffer[i] for i in indices]

        kspaces = torch.from_numpy(np.stack([b[0] for b in batch]))
        masks = torch.stack([b[1] for b in batch])
        targets = torch.stack([b[3] for b in batch])

        # Handle implant masks (may be None)
        if any(b[2] is not None for b in batch):
            imp_masks = []
            for b in batch:
                if b[2] is not None:
                    imp_masks.append(torch.from_numpy(b[2]).float())
                else:
                    h, w = targets.shape[-2], targets.shape[-1]
                    imp_masks.append(torch.zeros(h, w))
            implant_masks = torch.stack(imp_masks)
        else:
            implant_masks = None

        return kspaces, masks, implant_masks, targets

    def __len__(self):
        return len(self.buffer)


class PPOTrainer:
    """PPO trainer for TSE MRI acquisition."""

    def __init__(
        self,
        env: TSEEnv,
        agent: PPO,
        val_env: Optional[TSEEnv] = None,
        output_dir: str = './ppo_outputs',
        log_interval: int = 10,
        val_freq: int = 50,
        save_freq: int = 100,
        num_val_episodes: int = 20,
        reward_metric: str = 'ssim',
        use_auc_for_best: bool = False,
        mar_optimizer: Optional[torch.optim.Optimizer] = None,
        ma_varnet_optimizer: Optional[torch.optim.Optimizer] = None,
        ma_varnet_replay: Optional[MAVarNetReplayBuffer] = None,
        ma_varnet_cotrain_freq: int = 5,
        ma_varnet_loss_fn = None,
        device: str = 'cuda',
    ):
        self.env = env
        self.agent = agent
        self.val_env = val_env
        self.output_dir = output_dir
        self.log_interval = log_interval
        self.val_freq = val_freq
        self.save_freq = save_freq
        self.num_val_episodes = num_val_episodes
        self.reward_metric = reward_metric
        self.use_auc_for_best = use_auc_for_best
        self.mar_optimizer = mar_optimizer
        self.ma_varnet_optimizer = ma_varnet_optimizer
        self.ma_varnet_replay = ma_varnet_replay
        self.ma_varnet_cotrain_freq = ma_varnet_cotrain_freq
        self.ma_varnet_loss_fn = ma_varnet_loss_fn
        self.device = torch.device(device)

        os.makedirs(output_dir, exist_ok=True)

        # Training state
        self.episode_rewards: List[float] = []
        self.episode_scores: List[Dict[str, float]] = []
        # Best validation score (for the reward metric)
        # For mse/nmse, we track negative since lower is better
        self.best_val_score = -np.inf

        # Logging
        self.log_file = os.path.join(output_dir, 'training_log.json')
        self.logs: List[Dict] = []


    def update_mar_network(self) -> Optional[Dict[str, float]]:
        """
        Update MAR network with auxiliary supervision loss.

        Uses the current reconstruction from the environment and computes
        MSE loss against the clean ground truth.

        Returns:
            Dictionary with 'total' and 'mse' loss values,
            or None if MAR is not trainable
        """
        if self.mar_optimizer is None:
            return None

        mar_network = self.env.get_mar_network()
        if mar_network is None:
            return None

        # Get current reconstruction and ground truth from environment
        reconstruction = self.env._current_reconstruction  # (batch, H, W, 2)
        ground_truth = self.env._current_ground_truth  # (batch, H, W, 2)

        if reconstruction is None or ground_truth is None:
            return None

        # Convert to magnitude images
        recon_mag = np.sqrt(reconstruction[..., 0]**2 + reconstruction[..., 1]**2)
        gt_mag = np.sqrt(ground_truth[..., 0].numpy()**2 + ground_truth[..., 1].numpy()**2)

        batch_size = recon_mag.shape[0]
        total_mse_loss = 0.0

        for i in range(batch_size):
            # Normalize to [0, 1]
            recon_img = recon_mag[i]
            gt_img = gt_mag[i]

            recon_max = recon_img.max() + 1e-8
            recon_norm = recon_img / recon_max
            gt_norm = gt_img / recon_max  # Use same normalization for GT

            # Convert to tensors
            recon_tensor = torch.from_numpy(recon_norm).float().unsqueeze(0).unsqueeze(0).to(self.device)
            gt_tensor = torch.from_numpy(gt_norm).float().unsqueeze(0).unsqueeze(0).to(self.device)

            # Forward through MAR network
            mar_output = mar_network(recon_tensor)

            # Compute MSE loss
            mse_loss = F.mse_loss(mar_output, gt_tensor)
            total_mse_loss += mse_loss

        # Average losses over batch
        total_loss = total_mse_loss / batch_size

        loss_dict = {'mse': total_loss.item(), 'total': total_loss.item()}

        # Backward and update
        self.mar_optimizer.zero_grad()
        total_loss.backward()
        self.mar_optimizer.step()

        return loss_dict

    def update_ma_varnet(self) -> Optional[Dict[str, float]]:
        """
        Co-train MA-VarNet using replay buffer.

        Samples a batch from the replay buffer and performs one gradient step
        on the MA-VarNet reconstruction loss.

        Returns:
            Dictionary with loss values, or None if not applicable
        """
        if self.ma_varnet_optimizer is None or self.ma_varnet_replay is None:
            return None
        if len(self.ma_varnet_replay) < 4:
            return None

        ma_varnet = self.env.get_ma_varnet()
        if ma_varnet is None:
            return None

        ma_varnet.train()

        kspaces, masks, implant_masks, targets = self.ma_varnet_replay.sample(batch_size=4)
        kspaces = kspaces.permute(0, 3, 1, 2).float().to(self.device)  # (B, 2, H, W)
        masks = masks.float().to(self.device)
        targets = targets.permute(0, 3, 1, 2).float().to(self.device)  # (B, 2, H, W)
        if implant_masks is not None:
            implant_masks = implant_masks.float().to(self.device)

        # Forward
        imp_mask = implant_masks if implant_masks is not None and implant_masks.sum() > 0 else None
        if self.env.data_type == 'cartesian':
            pred = ma_varnet(kspaces, masks, imp_mask)
        else:
            trajectory = ma_varnet.default_trajectory.to(self.device)
            pred = ma_varnet(kspaces, trajectory, masks, imp_mask)

        # Compute loss
        loss, loss_dict = self.ma_varnet_loss_fn(pred, targets, masks)

        self.ma_varnet_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ma_varnet.parameters(), 1.0)
        self.ma_varnet_optimizer.step()

        return loss_dict

    def collect_rollout(self) -> Dict[str, float]:
        """
        Collect rollout data for PPO update.

        Returns:
            Dictionary with rollout statistics
        """
        rollout_rewards = []
        # Track all metrics for logging
        rollout_scores = {k: [] for k in ['ssim', 'psnr', 'mse', 'nmse']}
        episodes_completed = 0

        obs, meta = self.env.reset()
        episode_reward = 0
        episode_steps = 0

        while not self.agent.rollout_buffer.full:
            # Get action and value
            action, log_prob, entropy, value = self.agent.get_action_and_value(obs)

            # Step environment
            next_obs, reward, done, info = self.env.step([action])

            # Store transition
            self.agent.store_transition(
                obs=obs,
                action=action,
                reward=reward[0],
                value=value,
                log_prob=log_prob,
                done=done[0],
            )

            episode_reward += reward[0]
            episode_steps += 1

            if done[0]:
                rollout_rewards.append(episode_reward)
                # Track all metrics
                for k in rollout_scores:
                    rollout_scores[k].append(info['current_score'][k][0])
                episodes_completed += 1

                # Store episode data in MA-VarNet replay buffer
                if self.ma_varnet_replay is not None:
                    kspace_np = np.stack(self.env._current_k_space)
                    imp_mask = self.env._current_implant_masks[0] if self.env._current_implant_masks else None
                    self.ma_varnet_replay.add(
                        kspace=kspace_np[0],
                        mask=self.env._current_mask[0],
                        implant_mask=imp_mask,
                        target=self.env._current_ground_truth[0],
                    )

                # Reset — new episode starts, so last_done should be False
                # for correct bootstrapping if rollout ends here
                obs, meta = self.env.reset()
                last_done = False
                episode_reward = 0
                episode_steps = 0
            else:
                obs = next_obs
                last_done = done[0]

        # Compute returns and advantages
        # Use last_done (not done[0]) to correctly bootstrap after episode reset
        self.agent.compute_returns(obs, last_done)

        # Build return dict with all metrics
        result = {
            'mean_reward': np.mean(rollout_rewards) if rollout_rewards else 0,
            'episodes_completed': episodes_completed,
        }
        for k in rollout_scores:
            result[f'mean_{k}'] = np.mean(rollout_scores[k]) if rollout_scores[k] else 0

        return result

    def validate(self, num_episodes: int = None) -> Dict[str, float]:
        """
        Validate agent performance.

        Computes AUC (sum of metric values across all steps) for each metric,
        following the active-mri approach.

        Args:
            num_episodes: Number of validation episodes

        Returns:
            Dictionary with validation metrics (AUC for all metrics)
        """
        if num_episodes is None:
            num_episodes = self.num_val_episodes

        if self.val_env is None:
            return {}

        self.val_env.set_val(reset=True)

        # Set MAR network to eval mode for validation (matches test-time behavior)
        mar_network = self.val_env.get_mar_network()
        mar_was_training = False
        if mar_network is not None:
            mar_was_training = mar_network.training
            mar_network.eval()

        # Set MA-VarNet to eval mode for validation
        ma_varnet = self.val_env.get_ma_varnet()
        ma_varnet_was_training = False
        if ma_varnet is not None:
            ma_varnet_was_training = ma_varnet.training
            ma_varnet.eval()

        # Track AUC (sum across steps) and final scores for each metric
        val_aucs = {k: [] for k in ['ssim', 'psnr', 'mse', 'nmse']}
        val_finals = {k: [] for k in ['ssim', 'psnr', 'mse', 'nmse']}

        for _ in range(num_episodes):
            obs, meta = self.val_env.reset()
            if not obs:
                break

            # Track scores at each step for AUC calculation
            step_scores = {k: [meta['current_score'][k][0]] for k in val_aucs}

            done = [False]
            while not done[0]:
                # Deterministic action selection
                action = self.agent.get_action(obs, deterministic=True)
                obs, reward, done, info = self.val_env.step(action)

                for k in step_scores:
                    step_scores[k].append(info['current_score'][k][0])

            # Compute AUC (sum of scores across steps) for each metric
            for k in val_aucs:
                val_aucs[k].append(np.sum(step_scores[k]))
                val_finals[k].append(step_scores[k][-1])  # Final score

        # Restore MAR network to training mode if it was training before
        if mar_network is not None and mar_was_training:
            mar_network.train()

        # Restore MA-VarNet to training mode if it was training before
        if ma_varnet is not None and ma_varnet_was_training:
            ma_varnet.train()

        # Build result dict
        result = {}
        for k in val_aucs:
            result[f'val_{k}_auc_mean'] = np.mean(val_aucs[k])
            result[f'val_{k}_auc_std'] = np.std(val_aucs[k])
            result[f'val_{k}_final_mean'] = np.mean(val_finals[k])
            result[f'val_{k}_final_std'] = np.std(val_finals[k])

        return result

    def train(self, total_timesteps: int):
        """
        Train PPO agent.

        Args:
            total_timesteps: Total number of environment steps
        """
        print(f"\n{'='*60}")
        print("Starting PPO Training")
        print(f"{'='*60}")
        print(f"Total timesteps: {total_timesteps}")
        print(f"Rollout length: {self.agent.config.rollout_length}")
        print(f"Reward metric: {self.reward_metric}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*60}\n")

        self.env.set_training()
        update_count = 0

        while self.agent.total_steps < total_timesteps:
            # Update learning rate
            progress = self.agent.total_steps / total_timesteps
            self.agent.update_learning_rate(progress)

            # Collect rollout
            rollout_stats = self.collect_rollout()

            # PPO update
            update_metrics = self.agent.update()

            # MAR network update with auxiliary supervision loss (if trainable)
            mar_loss_dict = self.update_mar_network()
            if mar_loss_dict is not None:
                update_metrics['mar_loss'] = mar_loss_dict['total']
                update_metrics['mar_mse'] = mar_loss_dict['mse']

            # MA-VarNet co-training (if trainable)
            if (self.ma_varnet_optimizer is not None and
                    update_count % self.ma_varnet_cotrain_freq == 0):
                fi_loss = self.update_ma_varnet()
                if fi_loss is not None:
                    update_metrics['ma_varnet_loss'] = fi_loss['total']

            update_count += 1

            # Logging
            if update_count % self.log_interval == 0:
                current_lr = self.agent.optimizer.param_groups[0]['lr']
                # Show reward metric in log
                if self.reward_metric == 'combined_ssim_nmse':
                    # Show both SSIM and NMSE for combined metric
                    ssim_val = rollout_stats.get('mean_ssim', 0)
                    nmse_val = rollout_stats.get('mean_nmse', 0)
                    metric_str = f"SSIM: {ssim_val:.4f} | NMSE: {nmse_val:.4f}"
                else:
                    metric_val = rollout_stats.get(f'mean_{self.reward_metric}', 0)
                    metric_str = f"{self.reward_metric.upper()}: {metric_val:.4f}"
                log_str = (f"Update {update_count} | "
                           f"Steps: {self.agent.total_steps:,} | "
                           f"Reward: {rollout_stats['mean_reward']:.4f} | "
                           f"{metric_str} | "
                           f"Policy Loss: {update_metrics['policy_loss']:.4f} | "
                           f"Value Loss: {update_metrics['value_loss']:.4f} | "
                           f"Entropy: {update_metrics['entropy']:.4f}")
                # Add MAR loss if available
                if 'mar_loss' in update_metrics:
                    log_str += f" | MAR: {update_metrics['mar_loss']:.6f}"
                # Add MA-VarNet loss if available
                if 'ma_varnet_loss' in update_metrics:
                    log_str += f" | MA-VarNet: {update_metrics['ma_varnet_loss']:.6f}"
                log_str += f" | LR: {current_lr:.2e}"
                print(log_str)

                self.logs.append({
                    'update': update_count,
                    'timesteps': self.agent.total_steps,
                    **rollout_stats,
                    **update_metrics,
                    'lr': current_lr,
                })

            # Validation
            if update_count % self.val_freq == 0:
                val_metrics = self.validate()
                self.env.set_training()
                if val_metrics:
                    # Report AUC for all metrics
                    print(f"\n  Validation (AUC) | "
                          f"SSIM: {val_metrics['val_ssim_auc_mean']:.2f} | "
                          f"PSNR: {val_metrics['val_psnr_auc_mean']:.2f} | "
                          f"MSE: {val_metrics['val_mse_auc_mean']:.4f} | "
                          f"NMSE: {val_metrics['val_nmse_auc_mean']:.4f}")
                    print(f"  Validation (Final) | "
                          f"SSIM: {val_metrics['val_ssim_final_mean']:.4f} | "
                          f"PSNR: {val_metrics['val_psnr_final_mean']:.2f} | "
                          f"MSE: {val_metrics['val_mse_final_mean']:.6f} | "
                          f"NMSE: {val_metrics['val_nmse_final_mean']:.6f}\n")

                    self.logs[-1].update(val_metrics)

                    # Get validation score for the reward metric
                    # Select between AUC or final score based on use_auc_for_best flag
                    if self.use_auc_for_best:
                        metric_type = "AUC"
                        suffix = "_auc_mean"
                    else:
                        metric_type = "Final"
                        suffix = "_final_mean"

                    if self.reward_metric == 'combined_ssim_nmse':
                        # Combined metric: higher SSIM + lower NMSE = better
                        ssim_val = val_metrics[f'val_ssim{suffix}']
                        nmse_val = val_metrics[f'val_nmse{suffix}']
                        # Use same weighting as reward: SSIM (higher=better) - NMSE (lower=better)
                        val_score = ssim_val - nmse_val  # Both contribute positively when improving
                        val_metric_value = val_score
                    else:
                        val_metric_value = val_metrics[f'val_{self.reward_metric}{suffix}']
                        # For mse/nmse, lower is better, so negate for comparison
                        if self.reward_metric in ['mse', 'nmse']:
                            val_score = -val_metric_value
                        else:
                            val_score = val_metric_value

                    # Save best model based on reward_metric
                    if val_score > self.best_val_score:
                        self.best_val_score = val_score
                        self.agent.save(os.path.join(self.output_dir, 'best_model.pt'))
                        # Save best MAR network if trainable
                        if self.mar_optimizer is not None and self.env.get_mar_network() is not None:
                            self._save_mar_network(os.path.join(self.output_dir, 'mar_best.pt'))
                        # Save best MA-VarNet if trainable
                        if self.ma_varnet_optimizer is not None and self.env.get_ma_varnet() is not None:
                            self._save_ma_varnet(os.path.join(self.output_dir, 'ma_varnet_best.pt'))
                        if self.reward_metric == 'combined_ssim_nmse':
                            ssim_val = val_metrics[f'val_ssim{suffix}']
                            nmse_val = val_metrics[f'val_nmse{suffix}']
                            print(f"  New best model! Combined {metric_type}: SSIM={ssim_val:.4f}, NMSE={nmse_val:.6f}")
                        elif self.reward_metric in ['mse', 'nmse']:
                            print(f"  New best model! {self.reward_metric.upper()} {metric_type}: {val_metric_value:.6f} (lower is better)")
                        else:
                            print(f"  New best model! {self.reward_metric.upper()} {metric_type}: {val_metric_value:.4f}")

            # Save checkpoint
            if update_count % self.save_freq == 0:
                self.agent.save(os.path.join(self.output_dir, f'checkpoint_{update_count}.pt'))
                # Save fine-tuned MAR network if trainable
                if self.mar_optimizer is not None and self.env.get_mar_network() is not None:
                    self._save_mar_network(os.path.join(self.output_dir, f'mar_checkpoint_{update_count}.pt'))
                # Save fine-tuned MA-VarNet if trainable
                if self.ma_varnet_optimizer is not None and self.env.get_ma_varnet() is not None:
                    self._save_ma_varnet(os.path.join(self.output_dir, f'ma_varnet_checkpoint_{update_count}.pt'))
                self._save_logs()

        # Final save
        self.agent.save(os.path.join(self.output_dir, 'final_model.pt'))
        # Save fine-tuned MAR network
        if self.mar_optimizer is not None and self.env.get_mar_network() is not None:
            self._save_mar_network(os.path.join(self.output_dir, 'mar_final.pt'))
        # Save fine-tuned MA-VarNet
        if self.ma_varnet_optimizer is not None and self.env.get_ma_varnet() is not None:
            self._save_ma_varnet(os.path.join(self.output_dir, 'ma_varnet_final.pt'))
        self._save_logs()

        print(f"\n{'='*60}")
        print("Training Complete!")
        metric_type = "AUC" if self.use_auc_for_best else "Final"
        if self.reward_metric == 'combined_ssim_nmse':
            print(f"Best validation Combined {metric_type}: {self.best_val_score:.4f} (SSIM - NMSE)")
        elif self.reward_metric in ['mse', 'nmse']:
            print(f"Best validation {self.reward_metric.upper()} {metric_type}: {-self.best_val_score:.6f} (lower is better)")
        else:
            print(f"Best validation {self.reward_metric.upper()} {metric_type}: {self.best_val_score:.4f}")
        print(f"{'='*60}")

    def _save_logs(self):
        """Save training logs to JSON."""
        with open(self.log_file, 'w') as f:
            json.dump(self.logs, f, indent=2, cls=NumpyEncoder)

    def _save_mar_network(self, path: str):
        """Save the fine-tuned MAR network."""
        mar_network = self.env.get_mar_network()
        if mar_network is not None:
            torch.save({
                'model_state_dict': mar_network.state_dict(),
                'config': {
                    'model_type': 'fine_tuned',
                    'base_features': 32,
                    'residual': True,
                },
            }, path)
            print(f"  Saved fine-tuned MAR network to: {path}")

    def _save_ma_varnet(self, path: str):
        """Save the fine-tuned MA-VarNet."""
        ma_varnet = self.env.get_ma_varnet()
        if ma_varnet is not None:
            # Preserve original checkpoint config, update learned values
            saved_config = dict(self.env.get_ma_varnet_config())
            saved_config['mode'] = self.env.mode
            saved_config['data_type'] = self.env.data_type
            saved_config['init_lambda'] = ma_varnet.cascades[0].dc.lambda_reg.item()
            torch.save({
                'model_state_dict': ma_varnet.state_dict(),
                'config': saved_config,
            }, path)
            print(f"  Saved fine-tuned MA-VarNet to: {path}")


def main():
    args = parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Check device
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    # Performance optimizations for GPU
    if args.device.startswith('cuda'):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Create experiment directory (matching train_ddqn.py structure)
    if args.resume_from:
        # Use checkpoint's directory when resuming
        output_dir = os.path.dirname(args.resume_from)
        print(f"Resuming: Using checkpoint directory: {output_dir}")
    else:
        if args.exp_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            args.exp_name = f'ppo_{args.data_type}_{args.mode}_budget{args.budget}_{timestamp}'

        output_dir = os.path.join(args.output_dir, args.exp_name)
        os.makedirs(output_dir, exist_ok=True)

        # Save configuration (skip if resuming to avoid overwriting)
        config_path = os.path.join(output_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(vars(args), f, indent=2, cls=NumpyEncoder)

    print(f"\n{'='*60}")
    print("PPO Training for TSE Active MRI Acquisition")
    print(f"{'='*60}")
    print(f"Data type: {args.data_type}")
    print(f"Mode: {args.mode}")
    print(f"Initial lines/spokes: {args.initial_lines}")
    print(f"Budget: {args.budget}")
    print(f"Total acquired: {args.initial_lines + args.budget}")
    print(f"Reward metric: {args.reward_metric}")
    print(f"Device: {args.device}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # Validate trainable_mar requires mar_network_path
    if args.trainable_mar and not args.mar_network_path:
        raise ValueError("--trainable_mar requires --mar_network_path to be specified")
    if args.trainable_ma_varnet and not args.ma_varnet_path:
        raise ValueError("--trainable_ma_varnet requires --ma_varnet_path to be specified")

    # Create environment
    print("Creating environment...")
    env = TSEEnv(
        csv_path=args.csv_path,
        mode=args.mode,
        data_type=args.data_type,
        num_parallel_episodes=1,
        budget=args.budget,
        seed=args.seed,
        initial_num_lines=args.initial_lines,
        device=args.device,
        use_masked_loss=args.use_masked_loss,
        normalize_score=args.normalize_score,
        reward_metric=args.reward_metric,
        reward_scale=args.reward_scale,
        mar_network_path=args.mar_network_path,
        trainable_mar=args.trainable_mar,
        ma_varnet_path=args.ma_varnet_path,
        trainable_ma_varnet=args.trainable_ma_varnet,
        unfreeze_varnet_backbone=args.unfreeze_varnet_backbone,
        num_edge_slices=args.num_edge_slices,
    )

    print(f"Data type: {args.data_type}")
    print(f"K-space shape: {env.kspace_height} x {env.kspace_width}")
    if args.use_masked_loss:
        print(f"Masked loss: ENABLED (implant regions excluded from metrics)")
    if args.data_type == 'cartesian':
        print(f"Action space: {env.phase_encode_size} (phase encoding lines)")
    else:
        print(f"Action space: {env.phase_encode_size} (radial spokes)")
    print(f"Train samples: {env.get_num_train_samples()}")
    print(f"Val samples: {env.get_num_val_samples()}")

    # Create PPO config
    ppo_config = PPOConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        encoder_type=args.encoder_type,
        # ViT parameters
        vit_patch_size=args.vit_patch_size,
        vit_embed_dim=args.vit_embed_dim,
        vit_num_heads=args.vit_num_heads,
        vit_num_layers=args.vit_num_layers,
        vit_mlp_ratio=args.vit_mlp_ratio,
        vit_dropout=args.vit_dropout,
        # PPO parameters
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        value_loss_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        rollout_length=args.rollout_length,
        num_epochs=args.num_epochs,
        num_minibatches=args.num_minibatches,
    )

    # Create PPO agent
    # Use reconstruction dimensions (same as k-space for Cartesian, different for radial)
    agent = PPO(
        num_actions=env.phase_encode_size,
        input_height=env.recon_height,
        input_width=env.recon_width,
        config=ppo_config,
        device=args.device,
    )

    # Load checkpoint if resuming OR load weights for fine-tuning
    if args.resume_from:
        print(f"\nLoading checkpoint from: {args.resume_from}")
        agent.load(args.resume_from)
        print(f"Resumed from step {agent.total_steps}")
    elif args.finetune_from:
        print(f"\nLoading weights for fine-tuning from: {args.finetune_from}")
        checkpoint = torch.load(args.finetune_from, map_location=args.device, weights_only=False)
        if 'network' in checkpoint:
            agent.network.load_state_dict(checkpoint['network'])
        elif 'network_state_dict' in checkpoint:
            agent.network.load_state_dict(checkpoint['network_state_dict'])
        elif 'state_dict' in checkpoint:
            agent.network.load_state_dict(checkpoint['state_dict'])
        else:
            # Try loading directly as state dict
            agent.network.load_state_dict(checkpoint)
        print("Weights loaded. Starting fine-tuning from step 0 (optimizer reset).")
    elif args.bc_pretrain_path:
        print(f"\nLoading BC pre-trained weights from: {args.bc_pretrain_path}")
        agent.load_bc_pretrained(args.bc_pretrain_path)
        print("BC weights loaded. Starting RL fine-tuning from step 0.")

    print(f"\nPPO agent created:")
    print(f"  Encoder: {args.encoder_type.upper()}")
    print(f"  Parameters: {sum(p.numel() for p in agent.network.parameters()):,}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Rollout length: {args.rollout_length}")
    print(f"  PPO epochs: {args.num_epochs}")
    if args.encoder_type == 'vit':
        print(f"  ViT config: patch={args.vit_patch_size}, dim={args.vit_embed_dim}, "
              f"heads={args.vit_num_heads}, layers={args.vit_num_layers}")

    # Create MAR optimizer if trainable
    mar_optimizer = None
    if args.trainable_mar and env.is_mar_trainable():
        mar_network = env.get_mar_network()
        mar_optimizer = torch.optim.Adam(mar_network.parameters(), lr=args.mar_lr)
        print(f"\nEnd-to-end training ENABLED:")
        print(f"  MAR network: TRAINABLE")
        print(f"  MAR learning rate: {args.mar_lr}")
        print(f"  MAR parameters: {sum(p.numel() for p in mar_network.parameters()):,}")

    # Create MA-VarNet optimizer and replay buffer if trainable
    ma_varnet_optimizer = None
    ma_varnet_replay = None
    ma_varnet_loss_fn = None
    if args.trainable_ma_varnet and env.is_ma_varnet_trainable():
        from ma_varnet import MAVarNetLoss
        ma_varnet = env.get_ma_varnet()
        trainable_params = [p for p in ma_varnet.parameters() if p.requires_grad]
        ma_varnet_optimizer = torch.optim.Adam(trainable_params, lr=args.ma_varnet_lr)
        ma_varnet_replay = MAVarNetReplayBuffer(max_size=args.ma_varnet_replay_size)
        ma_varnet_loss_fn = MAVarNetLoss(lambda_k=0.0, lambda_img=1.0, lambda_ssim=0.3)
        print(f"\nMA-VarNet co-training ENABLED:")
        print(f"  Learning rate: {args.ma_varnet_lr}")
        print(f"  Co-train frequency: every {args.ma_varnet_cotrain_freq} updates")
        print(f"  Replay buffer size: {args.ma_varnet_replay_size}")
        print(f"  Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
        print(f"  Total parameters: {sum(p.numel() for p in ma_varnet.parameters()):,}")

    # Create trainer
    trainer = PPOTrainer(
        env=env,
        agent=agent,
        val_env=env,
        output_dir=output_dir,
        log_interval=args.log_interval,
        val_freq=args.val_freq,
        save_freq=args.save_freq,
        num_val_episodes=args.num_val_episodes,
        reward_metric=args.reward_metric,
        use_auc_for_best=args.use_auc_for_best,
        mar_optimizer=mar_optimizer,
        ma_varnet_optimizer=ma_varnet_optimizer,
        ma_varnet_replay=ma_varnet_replay,
        ma_varnet_cotrain_freq=args.ma_varnet_cotrain_freq,
        ma_varnet_loss_fn=ma_varnet_loss_fn,
        device=args.device,
    )

    # Train
    trainer.train(total_timesteps=args.total_timesteps)


if __name__ == '__main__':
    main()
