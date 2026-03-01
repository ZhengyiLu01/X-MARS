# Copyright (c) 2024
# PPO Agent for TSE Active MRI Acquisition

"""
PPO Agent for TSE Active MRI Acquisition
=========================================
Proximal Policy Optimization implementation for active MRI k-space acquisition
with TSE data and Metal Artifact Reduction (MAR) support.

PPO advantages over DDQN for this problem:
    - Directly outputs action probabilities (better for 200-action space)
    - Entropy bonus encourages exploration (more principled than ε-greedy)
    - Clipped objective prevents destructive policy updates
    - On-policy learning is more stable for sequential decisions

Standard PPO implementation for active MRI acquisition.
"""

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from tse_baselines import Policy


@dataclass
class PPOConfig:
    """Configuration for PPO agent."""
    # Network architecture
    hidden_size: int = 256
    num_hidden_layers: int = 3
    encoder_type: str = 'cnn'  # 'cnn' or 'vit'

    # ViT-specific parameters
    vit_patch_size: int = 16
    vit_embed_dim: int = 256
    vit_num_heads: int = 8
    vit_num_layers: int = 4
    vit_mlp_ratio: float = 4.0
    vit_dropout: float = 0.1

    # PPO hyperparameters
    learning_rate: float = 3e-4
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE lambda for advantage estimation
    clip_epsilon: float = 0.2  # PPO clipping parameter
    value_loss_coef: float = 0.5  # Value loss coefficient
    entropy_coef: float = 0.01  # Entropy bonus coefficient
    max_grad_norm: float = 0.5  # Gradient clipping

    # Training parameters
    rollout_length: int = 128  # Steps per rollout before update
    num_epochs: int = 4  # PPO epochs per update
    num_minibatches: int = 4  # Minibatches per epoch
    batch_size: int = 32  # Will be computed from rollout_length / num_minibatches

    # Learning rate schedule
    use_lr_decay: bool = True
    min_lr: float = 1e-5

    # Normalization
    use_observation_normalization: bool = True
    use_reward_normalization: bool = True

    # Input configuration
    use_reconstruction: bool = True  # Use reconstruction as input


class RunningMeanStd:
    """Running mean and standard deviation tracker."""

    def __init__(self, shape: Tuple[int, ...] = (), epsilon: float = 1e-8):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = epsilon

    def update(self, x: np.ndarray):
        """Update statistics with new batch of data."""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        """Update using Welford's online algorithm."""
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize input using running statistics."""
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)


class RolloutBuffer:
    """
    Rollout buffer for PPO (on-policy data collection).

    Stores trajectories and computes advantages using GAE.
    """

    def __init__(
        self,
        rollout_length: int,
        obs_shape: Tuple[int, ...],
        num_actions: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = 'cpu',
    ):
        self.rollout_length = rollout_length
        self.obs_shape = obs_shape
        self.num_actions = num_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = torch.device(device)

        # Pre-allocate buffers
        self.observations = np.zeros((rollout_length, *obs_shape), dtype=np.float32)
        self.masks = np.zeros((rollout_length, num_actions), dtype=np.float32)
        self.actions = np.zeros(rollout_length, dtype=np.int64)
        self.rewards = np.zeros(rollout_length, dtype=np.float32)
        self.values = np.zeros(rollout_length, dtype=np.float32)
        self.log_probs = np.zeros(rollout_length, dtype=np.float32)
        self.dones = np.zeros(rollout_length, dtype=np.float32)

        # Computed after rollout
        self.advantages = np.zeros(rollout_length, dtype=np.float32)
        self.returns = np.zeros(rollout_length, dtype=np.float32)

        self.position = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ):
        """Add a transition to the buffer."""
        self.observations[self.position] = obs
        self.masks[self.position] = mask
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.values[self.position] = value
        self.log_probs[self.position] = log_prob
        self.dones[self.position] = float(done)

        self.position += 1
        if self.position >= self.rollout_length:
            self.full = True

    def compute_returns_and_advantages(self, last_value: float, last_done: bool):
        """
        Compute returns and advantages using Generalized Advantage Estimation (GAE).

        Args:
            last_value: Value estimate of the last state
            last_done: Whether the last state was terminal
        """
        last_gae_lam = 0

        for step in reversed(range(self.rollout_length)):
            if step == self.rollout_length - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_value = self.values[step + 1]

            delta = (
                self.rewards[step]
                + self.gamma * next_value * next_non_terminal
                - self.values[step]
            )
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        self.returns = self.advantages + self.values

    def get_batches(self, num_minibatches: int):
        """
        Generate minibatches for PPO update.

        Yields batches of data as tensors on the specified device.
        """
        indices = np.arange(self.rollout_length)
        np.random.shuffle(indices)

        batch_size = self.rollout_length // num_minibatches

        for start in range(0, self.rollout_length, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]

            yield {
                'observations': torch.FloatTensor(self.observations[batch_indices]).to(self.device),
                'masks': torch.FloatTensor(self.masks[batch_indices]).to(self.device),
                'actions': torch.LongTensor(self.actions[batch_indices]).to(self.device),
                'old_log_probs': torch.FloatTensor(self.log_probs[batch_indices]).to(self.device),
                'advantages': torch.FloatTensor(self.advantages[batch_indices]).to(self.device),
                'returns': torch.FloatTensor(self.returns[batch_indices]).to(self.device),
            }

    def reset(self):
        """Reset buffer for new rollout."""
        self.position = 0
        self.full = False


class PatchEmbed(nn.Module):
    """Convert image to patch embeddings."""

    def __init__(
        self,
        img_height: int,
        img_width: int,
        patch_size: int,
        in_channels: int,
        embed_dim: int,
    ):
        super().__init__()
        self.img_height = img_height
        self.img_width = img_width
        self.patch_size = patch_size
        self.num_patches_h = img_height // patch_size
        self.num_patches_w = img_width // patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w

        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, height, width)
        Returns:
            (batch, num_patches, embed_dim)
        """
        x = self.proj(x)  # (batch, embed_dim, num_patches_h, num_patches_w)
        x = x.flatten(2).transpose(1, 2)  # (batch, num_patches, embed_dim)
        return x


class TransformerBlock(nn.Module):
    """Transformer encoder block with multi-head self-attention."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out

        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """
    Vision Transformer (ViT) encoder for image feature extraction.

    Converts input image to patch embeddings, adds positional encoding,
    and processes through transformer blocks.
    """

    def __init__(
        self,
        input_channels: int,
        input_height: int,
        input_width: int,
        patch_size: int = 16,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_height=input_height,
            img_width=input_width,
            patch_size=patch_size,
            in_channels=input_channels,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        # CLS token for aggregation
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embedding (learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        # Dropout after embedding
        self.pos_drop = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])

        # Final normalization
        self.norm = nn.LayerNorm(embed_dim)

        # Output size (for downstream layers)
        self.output_dim = embed_dim

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        # Initialize positional embedding
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Initialize other layers
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, height, width)
        Returns:
            (batch, embed_dim) - CLS token output
        """
        batch_size = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (batch, num_patches, embed_dim)

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch, num_patches + 1, embed_dim)

        # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final norm
        x = self.norm(x)

        # Return CLS token (global representation)
        return x[:, 0]


class CNNEncoder(nn.Module):
    """
    CNN encoder for image feature extraction.

    Original convolutional architecture for comparison with ViT.
    """

    def __init__(
        self,
        input_channels: int,
        input_height: int,
        input_width: int,
    ):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        # Calculate output size
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_height, input_width)
            conv_out = self.conv_layers(dummy)
            self.output_dim = conv_out.view(1, -1).size(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, height, width)
        Returns:
            (batch, output_dim) - flattened features
        """
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return x


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic network for PPO.

    Supports both CNN and ViT encoders for image processing,
    with separate actor (policy) and critic (value) heads.
    """

    def __init__(
        self,
        input_channels: int,
        input_height: int,
        input_width: int,
        num_actions: int,
        hidden_size: int = 256,
        num_hidden_layers: int = 3,
        encoder_type: str = 'cnn',
        # ViT parameters
        vit_patch_size: int = 16,
        vit_embed_dim: int = 256,
        vit_num_heads: int = 8,
        vit_num_layers: int = 4,
        vit_mlp_ratio: float = 4.0,
        vit_dropout: float = 0.1,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.encoder_type = encoder_type

        # Create encoder based on type
        if encoder_type == 'vit':
            self.encoder = ViTEncoder(
                input_channels=input_channels,
                input_height=input_height,
                input_width=input_width,
                patch_size=vit_patch_size,
                embed_dim=vit_embed_dim,
                num_heads=vit_num_heads,
                num_layers=vit_num_layers,
                mlp_ratio=vit_mlp_ratio,
                dropout=vit_dropout,
            )
            encoder_out_dim = self.encoder.output_dim
        else:  # 'cnn'
            self.encoder = CNNEncoder(
                input_channels=input_channels,
                input_height=input_height,
                input_width=input_width,
            )
            encoder_out_dim = self.encoder.output_dim

        # Shared hidden layers (after encoder)
        shared_layers = [nn.Linear(encoder_out_dim, hidden_size), nn.ReLU()]
        for _ in range(num_hidden_layers - 2):
            shared_layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        self.shared_layers = nn.Sequential(*shared_layers)

        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions),
        )

        # Critic head (value)
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

        # Initialize weights (only for non-ViT parts, ViT has its own init)
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights using orthogonal initialization."""
        # Only initialize shared layers and heads (encoder has its own init)
        for module in [self.shared_layers, self.actor, self.critic]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # Smaller initialization for output layers
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor (batch, channels, height, width)
            mask: Current acquisition mask (batch, num_actions), 1 = already acquired

        Returns:
            Tuple of (action_logits, values)
        """
        # Extract features using encoder
        features = self.encoder(x)
        features = self.shared_layers(features)

        # Actor: action logits
        action_logits = self.actor(features)

        # Mask out already acquired lines (set to very negative)
        action_logits = action_logits - 1e10 * mask

        # Critic: state value
        values = self.critic(features).squeeze(-1)

        return action_logits, values

    def get_action_and_value(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action, log probability, entropy, and value.

        Args:
            x: Input tensor
            mask: Acquisition mask
            action: Optional action to evaluate (for training)

        Returns:
            Tuple of (action, log_prob, entropy, value)
        """
        action_logits, value = self.forward(x, mask)

        # Create distribution
        probs = F.softmax(action_logits, dim=-1)
        dist = Categorical(probs)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value


class SimpleMLP_AC(nn.Module):
    """
    Simple MLP Actor-Critic that uses only the mask as input.

    Useful for ablation studies and faster training.
    """

    def __init__(
        self,
        num_actions: int,
        hidden_size: int = 256,
        num_hidden_layers: int = 3,
    ):
        super().__init__()

        self.num_actions = num_actions

        # Shared layers
        shared_layers = [nn.Linear(num_actions, hidden_size), nn.ReLU()]
        for _ in range(num_hidden_layers - 1):
            shared_layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        self.shared = nn.Sequential(*shared_layers)

        # Actor head
        self.actor = nn.Linear(hidden_size, num_actions)

        # Critic head
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward using only mask."""
        features = self.shared(mask)
        action_logits = self.actor(features) - 1e10 * mask
        values = self.critic(features).squeeze(-1)
        return action_logits, values

    def get_action_and_value(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log probability, entropy, and value."""
        action_logits, value = self.forward(x, mask)
        probs = F.softmax(action_logits, dim=-1)
        dist = Categorical(probs)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value


def encode_observation_ppo(
    obs: Dict[str, Any],
    use_reconstruction: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode observation dictionary into numpy arrays for PPO.

    Args:
        obs: Observation from environment
        use_reconstruction: Whether to include reconstruction image

    Returns:
        Tuple of (state_array, mask_array)
    """
    mask = obs['mask'].cpu().numpy()

    if use_reconstruction:
        recon = obs['reconstruction'].cpu().numpy()
        if recon.ndim == 4:
            recon = recon.transpose(0, 3, 1, 2)
        else:
            recon = recon.transpose(2, 0, 1)
            recon = recon[np.newaxis, ...]

        # Compute magnitude
        magnitude = np.sqrt(recon[:, 0]**2 + recon[:, 1]**2)
        magnitude = magnitude[:, np.newaxis, :, :]

        # Add mask as channel
        mask_channel = mask[:, np.newaxis, np.newaxis, :]
        mask_channel = np.broadcast_to(
            mask_channel,
            (mask.shape[0], 1, magnitude.shape[2], mask.shape[1])
        )

        state = np.concatenate([magnitude, mask_channel], axis=1)
    else:
        state = mask

    return state.astype(np.float32), mask.astype(np.float32)


class PPO(Policy):
    """
    Proximal Policy Optimization agent for active MRI k-space acquisition.

    Args:
        num_actions: Number of k-space lines (action space size)
        input_height: Height of reconstruction image
        input_width: Width of reconstruction image
        config: PPOConfig with hyperparameters
        device: Torch device
    """

    def __init__(
        self,
        num_actions: int,
        input_height: int,
        input_width: int,
        config: Optional[PPOConfig] = None,
        device: str = 'cpu',
    ):
        super().__init__()

        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.num_actions = num_actions
        self.input_height = input_height
        self.input_width = input_width

        # Create network
        if self.config.use_reconstruction:
            self.network = ActorCriticNetwork(
                input_channels=2,  # magnitude + mask
                input_height=input_height,
                input_width=input_width,
                num_actions=num_actions,
                hidden_size=self.config.hidden_size,
                num_hidden_layers=self.config.num_hidden_layers,
                encoder_type=self.config.encoder_type,
                # ViT parameters
                vit_patch_size=self.config.vit_patch_size,
                vit_embed_dim=self.config.vit_embed_dim,
                vit_num_heads=self.config.vit_num_heads,
                vit_num_layers=self.config.vit_num_layers,
                vit_mlp_ratio=self.config.vit_mlp_ratio,
                vit_dropout=self.config.vit_dropout,
            ).to(self.device)
            obs_shape = (2, input_height, input_width)
        else:
            self.network = SimpleMLP_AC(
                num_actions=num_actions,
                hidden_size=self.config.hidden_size,
                num_hidden_layers=self.config.num_hidden_layers,
            ).to(self.device)
            obs_shape = (num_actions,)

        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.config.learning_rate,
            eps=1e-5,
        )

        # Rollout buffer
        self.rollout_buffer = RolloutBuffer(
            rollout_length=self.config.rollout_length,
            obs_shape=obs_shape,
            num_actions=num_actions,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            device=device,
        )

        # Observation normalization (only for magnitude channel)
        if self.config.use_observation_normalization and self.config.use_reconstruction:
            self.obs_rms = RunningMeanStd(shape=(1, input_height, input_width))
        else:
            self.obs_rms = None

        # Reward normalization
        if self.config.use_reward_normalization:
            self.reward_rms = RunningMeanStd(shape=())
            self.return_rms = RunningMeanStd(shape=())
        else:
            self.reward_rms = None
            self.return_rms = None

        # Training state
        self.total_steps = 0
        self.updates = 0

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Normalize observation (only magnitude channel)."""
        if self.obs_rms is None or not self.config.use_reconstruction:
            return obs

        normalized = obs.copy()
        # Only normalize channel 0 (magnitude)
        normalized[:, 0:1] = self.obs_rms.normalize(obs[:, 0:1])
        return normalized

    def _update_obs_stats(self, obs: np.ndarray):
        """Update observation normalization statistics."""
        if self.obs_rms is not None and self.config.use_reconstruction:
            self.obs_rms.update(obs[:, 0:1])

    def get_action(
        self,
        obs: Dict[str, Any],
        deterministic: bool = False,
        **kwargs
    ) -> List[int]:
        """
        Select action using current policy.

        Args:
            obs: Observation dictionary from environment
            deterministic: If True, select most probable action

        Returns:
            List of action indices
        """
        with torch.no_grad():
            self.network.eval()
            state, mask = encode_observation_ppo(obs, self.config.use_reconstruction)

            # Normalize observation
            state = self._normalize_obs(state)

            state_tensor = torch.FloatTensor(state).to(self.device)
            mask_tensor = torch.FloatTensor(mask).to(self.device)

            action_logits, _ = self.network(state_tensor, mask_tensor)

            if deterministic:
                actions = action_logits.argmax(dim=-1).cpu().tolist()
            else:
                probs = F.softmax(action_logits, dim=-1)
                dist = Categorical(probs)
                actions = dist.sample().cpu().tolist()

        return actions if isinstance(actions, list) else [actions]

    def get_action_and_value(
        self,
        obs: Dict[str, Any],
        action: Optional[int] = None,
    ) -> Tuple[int, float, float, float]:
        """
        Get action, log probability, entropy, and value for a single observation.

        Used during rollout collection.
        """
        state, mask = encode_observation_ppo(obs, self.config.use_reconstruction)

        # Update normalization stats
        self._update_obs_stats(state)

        # Normalize
        state = self._normalize_obs(state)

        state_tensor = torch.FloatTensor(state).to(self.device)
        mask_tensor = torch.FloatTensor(mask).to(self.device)

        action_tensor = None
        if action is not None:
            action_tensor = torch.LongTensor([action]).to(self.device)

        with torch.no_grad():
            self.network.eval()
            action_out, log_prob, entropy, value = self.network.get_action_and_value(
                state_tensor, mask_tensor, action_tensor
            )

        return (
            action_out[0].item(),
            log_prob[0].item(),
            entropy[0].item(),
            value[0].item(),
        )

    def store_transition(
        self,
        obs: Dict[str, Any],
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ):
        """Store transition in rollout buffer."""
        state, mask = encode_observation_ppo(obs, self.config.use_reconstruction)
        state = self._normalize_obs(state)

        self.rollout_buffer.add(
            obs=state[0],
            mask=mask[0],
            action=action,
            reward=reward,
            value=value,
            log_prob=log_prob,
            done=done,
        )

        self.total_steps += 1

    def compute_returns(self, last_obs: Dict[str, Any], last_done: bool):
        """Compute returns and advantages for the rollout buffer."""
        # Get last value
        state, mask = encode_observation_ppo(last_obs, self.config.use_reconstruction)
        state = self._normalize_obs(state)

        state_tensor = torch.FloatTensor(state).to(self.device)
        mask_tensor = torch.FloatTensor(mask).to(self.device)

        with torch.no_grad():
            _, last_value = self.network(state_tensor, mask_tensor)
            last_value = last_value[0].item()

        self.rollout_buffer.compute_returns_and_advantages(last_value, last_done)

    def update(self) -> Dict[str, float]:
        """
        Perform PPO update using collected rollout data.

        Returns:
            Dictionary with training metrics
        """
        self.network.train()

        # Normalize advantages
        advantages = self.rollout_buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.rollout_buffer.advantages = advantages

        # Training metrics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_approx_kl = 0
        num_updates = 0

        for epoch in range(self.config.num_epochs):
            for batch in self.rollout_buffer.get_batches(self.config.num_minibatches):
                observations = batch['observations']
                masks = batch['masks']
                actions = batch['actions']
                old_log_probs = batch['old_log_probs']
                batch_advantages = batch['advantages']
                returns = batch['returns']

                # Get current policy outputs
                _, new_log_probs, entropy, values = self.network.get_action_and_value(
                    observations, masks, actions
                )

                # Compute ratio
                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)

                # Approximate KL divergence for monitoring
                approx_kl = ((ratio - 1) - log_ratio).mean()

                # Clipped surrogate objective
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.clip_epsilon,
                    1 + self.config.clip_epsilon
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (clipped)
                value_loss = F.mse_loss(values, returns)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.config.max_grad_norm
                )
                self.optimizer.step()

                # Accumulate metrics
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                total_approx_kl += approx_kl.item()
                num_updates += 1

        self.updates += 1

        # Reset buffer for next rollout
        self.rollout_buffer.reset()

        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates,
            'approx_kl': total_approx_kl / num_updates,
            'total_steps': self.total_steps,
        }

    def update_learning_rate(self, progress: float):
        """
        Update learning rate based on training progress.

        Args:
            progress: Training progress from 0 to 1
        """
        if not self.config.use_lr_decay:
            return

        lr = self.config.learning_rate * (1 - progress) + self.config.min_lr * progress
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def save(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'updates': self.updates,
            'config': self.config,
        }

        if self.obs_rms is not None:
            checkpoint['obs_rms'] = {
                'mean': self.obs_rms.mean,
                'var': self.obs_rms.var,
                'count': self.obs_rms.count,
            }

        torch.save(checkpoint, path)

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint['network'])
        if 'optimizer' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.total_steps = checkpoint.get('total_steps', 0)
        self.updates = checkpoint.get('updates', 0)

        if 'config' in checkpoint:
            self.config = checkpoint['config']

        if 'obs_rms' in checkpoint and self.obs_rms is not None:
            self.obs_rms.mean = checkpoint['obs_rms']['mean']
            self.obs_rms.var = checkpoint['obs_rms']['var']
            self.obs_rms.count = checkpoint['obs_rms']['count']

    def load_bc_pretrained(self, path: str):
        """
        Load network weights from Behavior Cloning pre-trained checkpoint.

        Only loads network weights, not optimizer state or training counters.
        This allows starting RL fine-tuning from step 0.

        Args:
            path: Path to BC checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # BC checkpoints use 'network_state_dict' key
        if 'network_state_dict' in checkpoint:
            self.network.load_state_dict(checkpoint['network_state_dict'])
        elif 'network' in checkpoint:
            # Fallback for PPO-style checkpoints
            self.network.load_state_dict(checkpoint['network'])
        else:
            raise ValueError(f"Cannot find network weights in checkpoint: {path}")

        # Reset training counters (start fresh for RL)
        self.total_steps = 0
        self.updates = 0

        # Optionally load config if available
        if 'config' in checkpoint:
            # Only update architecture params, not training params
            bc_config = checkpoint['config']
            if hasattr(bc_config, 'hidden_size'):
                print(f"  BC model hidden_size: {bc_config.hidden_size}")

        print(f"  Loaded BC pre-trained weights from: {path}")
        if checkpoint.get('bc_pretrained', False):
            print(f"  BC validation accuracy was: {checkpoint.get('val_acc', 'N/A'):.4f}")


# Test
if __name__ == "__main__":
    print("Testing PPO Agent...")

    # Create dummy observation
    batch_size = 1
    height, width = 400, 200

    obs = {
        'reconstruction': torch.randn(batch_size, height, width, 2),
        'mask': torch.zeros(batch_size, width),
    }
    obs['mask'][:, 96:104] = 1  # 8 initial lines

    # Create agent
    config = PPOConfig(
        hidden_size=128,
        num_hidden_layers=2,
        rollout_length=16,
        num_epochs=2,
        num_minibatches=4,
    )

    agent = PPO(
        num_actions=width,
        input_height=height,
        input_width=width,
        config=config,
        device='cpu',
    )

    print(f"Agent created with {sum(p.numel() for p in agent.network.parameters())} parameters")

    # Test get_action
    actions = agent.get_action(obs)
    print(f"Actions: {actions}")

    # Test get_action_and_value
    action, log_prob, entropy, value = agent.get_action_and_value(obs)
    print(f"Action: {action}, Log prob: {log_prob:.4f}, Entropy: {entropy:.4f}, Value: {value:.4f}")

    # Test rollout collection
    for i in range(16):
        action, log_prob, entropy, value = agent.get_action_and_value(obs)
        agent.store_transition(obs, action, 0.1, value, log_prob, i == 15)

    # Test update
    agent.compute_returns(obs, True)
    metrics = agent.update()
    print(f"Update metrics: {metrics}")

    print("PPO test passed!")
