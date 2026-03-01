# Copyright (c) 2024
# MA-VarNet Pretraining Script

"""
MA-VarNet Pretraining
=====================
Pretrain MA-VarNet for MRI reconstruction with random undersampling masks.
Trained independently before co-training with RL agent.

Usage:
    # Cartesian clean
    python train_ma_varnet.py --mode clean --data_type cartesian --epochs 80

    # Cartesian MAR
    python train_ma_varnet.py --mode mar --data_type cartesian --epochs 80

    # Radial MAR
    python train_ma_varnet.py --mode mar --data_type radial --epochs 80
"""

import argparse
import json
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if hasattr(obj, 'item'):
            return obj.item()
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        return super().default(obj)

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
import torch.utils.data
from scipy.ndimage import zoom
from skimage.metrics import structural_similarity as ssim

from ma_varnet import (
    CartesianMAVarNet,
    MAVarNetLoss,
    RadialMAVarNet,
    get_ma_varnet,
    migrate_state_dict,
)
from tse_dataloader import TSEDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Pretrain MA-VarNet for MRI reconstruction')

    # Data
    parser.add_argument('--csv_path', type=str,
                        default='dataset_split.csv',
                        help='Path to dataset CSV')
    parser.add_argument('--mode', type=str, default='mar',
                        choices=['clean', 'metal', 'mar'],
                        help='Experiment mode')
    parser.add_argument('--data_type', type=str, default='cartesian',
                        choices=['cartesian', 'radial'],
                        help='K-space data type')
    parser.add_argument('--num_edge_slices', type=int, default=2,
                        help='Number of edge slices to skip per subject')

    # Model
    parser.add_argument('--num_cascades', type=int, default=6,
                        help='Number of unrolled cascades')
    parser.add_argument('--hidden_channels', type=int, default=64,
                        help='CNN hidden channel dimension')
    parser.add_argument('--init_lambda', type=float, default=0.1,
                        help='Initial DC regularization weight')
    parser.add_argument('--cg_iters', type=int, default=5,
                        help='CG iterations (radial only)')

    # VarNet cascade backbone
    parser.add_argument('--varnet_channels', type=int, default=30,
                        help='Hidden channels for VarNet U-Net cascade (default 30)')
    parser.add_argument('--varnet_levels', type=int, default=2,
                        help='U-Net downsample levels for VarNet cascade (default 2)')

    # Mask generation
    parser.add_argument('--min_acceleration', type=float, default=4.0,
                        help='Minimum acceleration factor')
    parser.add_argument('--max_acceleration', type=float, default=8.0,
                        help='Maximum acceleration factor')
    parser.add_argument('--initial_lines', type=int, default=8,
                        help='Number of ACS center lines always acquired')

    # Baseline mode
    parser.add_argument('--no_implant_mask', action='store_true',
                        help='Force implant_mask=None (vanilla baseline: no mask passed to model)')

    # Loss
    parser.add_argument('--lambda_img', type=float, default=1.0,
                        help='Image L1 loss weight')
    parser.add_argument('--lambda_ssim', type=float, default=0.3,
                        help='SSIM loss weight')
    parser.add_argument('--lambda_k', type=float, default=0.0,
                        help='K-space loss weight')

    # PostUNet (inside each cascade, magnitude-domain artifact reduction)
    parser.add_argument('--post_unet', action='store_true', default=False,
                        help='Add PostUNet inside each cascade (magnitude domain artifact reduction)')
    parser.add_argument('--post_unet_channels', type=int, default=32,
                        help='Base features for PostUNet')
    parser.add_argument('--post_unet_no_residual', action='store_true',
                        help='Disable residual connection in PostUNet')
    parser.add_argument('--post_unet_arch', type=str, default='unet',
                        choices=['unet', 'nafnet'],
                        help='PostUNet architecture (default: unet)')
    parser.add_argument('--pretrained_varnet', type=str, default=None,
                        help='Load pretrained VarNet and freeze. Only PostUNets are trained. Requires --post_unet.')
    parser.add_argument('--no_freeze', action='store_true', default=False,
                        help='With --pretrained_varnet: load weights but do NOT freeze. For joint fine-tuning (stage3).')

    # Training
    parser.add_argument('--epochs', type=int, default=80,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping norm')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader workers (0 recommended due to h5py fork issues)')

    # Output
    parser.add_argument('--output_dir', type=str,
                        default='./output',
                        help='Base output directory')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name (auto-generated if not provided)')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda, cuda:0, cuda:1, cpu)')
    parser.add_argument('--val_freq', type=int, default=1,
                        help='Validate every N epochs')
    parser.add_argument('--early_stop_patience', type=int, default=15,
                        help='Early stopping patience (in validation epochs)')
    parser.add_argument('--augment', action='store_true', default=False,
                        help='Enable data augmentation (flips + 90° rotations)')

    return parser.parse_args()


# =============================================================================
# Mask Generation — Cartesian
# =============================================================================

CARTESIAN_MASK_POLICIES = ['random', 'low_freq_bias', 'center_out', 'equispaced']

def generate_cartesian_mask(
    num_lines: int,
    acceleration: float,
    initial_lines: int,
    rng: np.random.RandomState,
    policy: str = 'random',
) -> np.ndarray:
    """
    Generate a Cartesian undersampling mask along phase-encode lines.

    Initial ACS lines are always at the center of k-space.

    Args:
        num_lines: Total number of phase-encoding lines (e.g., 200)
        acceleration: Acceleration factor (e.g., 4 means 25% sampled)
        initial_lines: Number of center ACS lines always included
        rng: Random state
        policy: One of 'random', 'low_freq_bias', 'center_out', 'equispaced'

    Returns:
        Binary mask (num_lines,)
    """
    num_sampled = max(int(num_lines / acceleration), initial_lines + 1)
    mask = np.zeros(num_lines, dtype=np.float32)

    # Always include center ACS lines
    center = num_lines // 2
    acs_start = center - initial_lines // 2
    acs_end = acs_start + initial_lines
    mask[acs_start:acs_end] = 1

    remaining = num_sampled - int(mask.sum())
    if remaining <= 0:
        return mask

    available = np.where(mask == 0)[0]

    if policy == 'random':
        chosen = rng.choice(available, size=min(remaining, len(available)), replace=False)
        mask[chosen] = 1

    elif policy == 'low_freq_bias':
        # Gaussian probability centered on k-space center
        probs = np.exp(-0.5 * ((available - center) / (num_lines / 6)) ** 2)
        probs = probs / probs.sum()
        chosen = rng.choice(available, size=min(remaining, len(available)), replace=False, p=probs)
        mask[chosen] = 1

    elif policy == 'center_out':
        # Deterministic: sample outward from center
        distances = np.abs(available - center)
        sorted_idx = np.argsort(distances)
        chosen = available[sorted_idx[:remaining]]
        mask[chosen] = 1

    elif policy == 'equispaced':
        # Equispaced sampling with random offset
        step = max(1, num_lines // num_sampled)
        offset = rng.randint(0, step)
        indices = np.arange(offset, num_lines, step)
        mask[indices] = 1
        # Ensure ACS
        mask[acs_start:acs_end] = 1

    return mask


# =============================================================================
# Mask Generation — Radial
# =============================================================================

RADIAL_MASK_POLICIES = ['random', 'golden_angle', 'equispaced', 'sequential']
GOLDEN_ANGLE_DEG = 180.0 * (3.0 - 5.0 ** 0.5)  # ~111.246°

def generate_radial_mask(
    num_spokes: int,
    acceleration: float,
    initial_spokes: int,
    rng: np.random.RandomState,
    policy: str = 'random',
) -> np.ndarray:
    """
    Generate a radial undersampling mask (spoke selection).

    Initial spokes are evenly distributed in angle (matching tse_env.py convention).
    All spokes pass through k-space center, so there is no "ACS center" concept.

    Args:
        num_spokes: Total number of spokes (e.g., 200)
        acceleration: Acceleration factor (e.g., 4 means 25% sampled)
        initial_spokes: Number of initial evenly-spaced spokes always included
        rng: Random state
        policy: One of 'random', 'golden_angle', 'equispaced', 'sequential'

    Returns:
        Binary mask (num_spokes,)
    """
    num_sampled = max(int(num_spokes / acceleration), initial_spokes + 1)
    mask = np.zeros(num_spokes, dtype=np.float32)

    # Initial spokes: evenly distributed (same as tse_env._create_initial_mask)
    step = num_spokes // initial_spokes
    for i in range(initial_spokes):
        spoke_idx = (i * step) % num_spokes
        mask[spoke_idx] = 1

    remaining = num_sampled - int(mask.sum())
    if remaining <= 0:
        return mask

    available = np.where(mask == 0)[0]

    if policy == 'random':
        chosen = rng.choice(available, size=min(remaining, len(available)), replace=False)
        mask[chosen] = 1

    elif policy == 'golden_angle':
        # Golden angle increments from a random starting spoke
        initial_indices = np.where(mask == 1)[0]
        start_spoke = initial_indices[-1] if len(initial_indices) > 0 else 0
        angle_per_spoke = 180.0 / num_spokes
        angle = (start_spoke * angle_per_spoke + GOLDEN_ANGLE_DEG) % 180.0

        sampled = set(np.where(mask == 1)[0].tolist())
        count = 0
        for _ in range(num_spokes * 2):
            idx = int(angle / angle_per_spoke) % num_spokes
            if idx not in sampled:
                sampled.add(idx)
                mask[idx] = 1
                count += 1
                if count >= remaining:
                    break
            angle = (angle + GOLDEN_ANGLE_DEG) % 180.0

    elif policy == 'equispaced':
        # Evenly distributed spoke indices with random offset
        total_step = max(1, num_spokes // num_sampled)
        offset = rng.randint(0, total_step)
        indices = np.arange(offset, num_spokes, total_step)
        mask[indices] = 1
        # Re-ensure initial spokes
        for i in range(initial_spokes):
            mask[(i * step) % num_spokes] = 1

    elif policy == 'sequential':
        # Sequential spoke selection from random start (worst-case angular coverage)
        start = rng.randint(0, num_spokes)
        count = 0
        for offset in range(num_spokes):
            idx = (start + offset) % num_spokes
            if mask[idx] == 0:
                mask[idx] = 1
                count += 1
                if count >= remaining:
                    break

    return mask


# Keep backward-compatible alias
def generate_random_mask(
    num_lines: int,
    acceleration: float,
    initial_lines: int,
    rng: np.random.RandomState,
    policy: str = 'random',
) -> np.ndarray:
    """Backward-compatible alias — dispatches to Cartesian mask generator."""
    return generate_cartesian_mask(num_lines, acceleration, initial_lines, rng, policy)


# =============================================================================
# Dataset
# =============================================================================

class MAVarNetPretrainDataset(torch.utils.data.Dataset):
    """
    Dataset for MA-VarNet pretraining with random undersampling masks.

    Wraps TSEDataset and adds on-the-fly mask generation from a mixture of policies.
    Uses Cartesian-specific policies (center_out, low_freq_bias, etc.) for Cartesian
    and radial-specific policies (golden_angle, sequential, etc.) for radial.
    """

    def __init__(
        self,
        csv_path: str,
        split: str,
        mode: str = 'mar',
        data_type: str = 'cartesian',
        num_edge_slices: int = 2,
        min_acceleration: float = 4.0,
        max_acceleration: float = 8.0,
        initial_lines: int = 8,
        seed: Optional[int] = None,
        augment: bool = False,
        load_dfmap: bool = False,
    ):
        self.min_af = min_acceleration
        self.max_af = max_acceleration
        self.initial_lines = initial_lines
        self.data_type = data_type
        self.augment = augment
        self.load_dfmap = load_dfmap
        self.rng = np.random.RandomState(seed)

        # Select mask policies based on data type
        if data_type == 'cartesian':
            self.mask_policies = CARTESIAN_MASK_POLICIES
            self.mask_generator = generate_cartesian_mask
        else:
            self.mask_policies = RADIAL_MASK_POLICIES
            self.mask_generator = generate_radial_mask

        # Load implant masks for metal/mar modes
        load_mask = mode in ['metal', 'mar']

        if data_type == 'cartesian':
            self.dataset = TSEDataset(
                csv_path=csv_path,
                split=split,
                mode=mode,
                num_edge_slices=num_edge_slices,
                normalize=True,
                load_implant_mask=load_mask,
                load_dfmap=load_dfmap,
            )
        else:
            from tse_dataloader import RadialTSEDataset
            self.dataset = RadialTSEDataset(
                csv_path=csv_path,
                split=split,
                mode=mode,
                num_edge_slices=num_edge_slices,
                normalize=True,
                load_implant_mask=load_mask,
                load_dfmap=load_dfmap,
            )

        # Inferred radial dimensions (set during precaching from first sample)
        self.n_spokes = None
        self.n_samples = None
        self.im_size = None  # (H, W) of reconstructed image

        # Pre-cache all data to RAM to avoid slow disk I/O during training
        self.cache = []
        self._precache_all()

    def _precache_all(self):
        """Load all samples into RAM at startup."""
        n = len(self.dataset)
        print(f"  Pre-caching {n} samples to RAM...")
        for i in range(n):
            sample = self.dataset[i]
            kspace_real, _, target_real, attrs, subject_name, slice_idx = sample

            # Convert to channels-first: (H, W, 2) → (2, H, W)
            kspace = np.transpose(kspace_real, (2, 0, 1)).astype(np.float32)
            target = np.transpose(target_real, (2, 0, 1)).astype(np.float32)

            # Infer radial dimensions from first sample
            if self.data_type != 'cartesian' and self.n_spokes is None:
                self.n_spokes = kspace.shape[1]   # (2, n_spokes, n_samples)
                self.n_samples = kspace.shape[2]
                self.im_size = (target.shape[1], target.shape[2])  # (H, W)
                print(f"  Radial dims: n_spokes={self.n_spokes}, n_samples={self.n_samples}, im_size={self.im_size}")

            # Implant mask
            implant_mask = attrs.get('implant_mask', None)
            if implant_mask is None:
                if self.data_type == 'cartesian':
                    implant_mask = np.zeros((kspace_real.shape[0], kspace_real.shape[1]), dtype=np.float32)
                else:
                    implant_mask = np.zeros((target.shape[1], target.shape[2]), dtype=np.float32)
            else:
                implant_mask = implant_mask.astype(np.float32)

            # dfmap (normalized, from simulation)
            dfmap = attrs.get('dfmap', None)
            if dfmap is None:
                if self.data_type == 'cartesian':
                    dfmap = np.zeros((kspace_real.shape[0], kspace_real.shape[1]), dtype=np.float32)
                else:
                    dfmap = np.zeros((target.shape[1], target.shape[2]), dtype=np.float32)
            else:
                dfmap = dfmap.astype(np.float32)

            # Determine num_lines for mask generation
            if self.data_type == 'cartesian':
                num_lines = kspace_real.shape[1]
            else:
                num_lines = kspace_real.shape[0]

            self.cache.append((kspace, target, implant_mask, num_lines, dfmap))

            if (i + 1) % 500 == 0:
                print(f"    Cached {i+1}/{n} samples")

        print(f"  Pre-caching complete: {n} samples in RAM")

    def __len__(self):
        return len(self.cache)

    def _augment_image(self, img_2hw: np.ndarray, mask_hw: np.ndarray, dfmap_hw: np.ndarray):
        """Apply random spatial augmentations to image-domain data.

        Augmentations are applied in image domain BEFORE k-space is generated,
        so the k-space remains consistent with the augmented image.

        Args:
            img_2hw: (2, H, W) complex image as real channels
            mask_hw: (H, W) implant mask
            dfmap_hw: (H, W) normalized dfmap

        Returns:
            img_2hw, mask_hw, dfmap_hw (augmented copies)
        """
        img_2hw = img_2hw.copy()
        mask_hw = mask_hw.copy()
        dfmap_hw = dfmap_hw.copy()

        # Random horizontal flip
        if self.rng.rand() > 0.5:
            img_2hw = np.flip(img_2hw, axis=2).copy()  # flip W
            mask_hw = np.flip(mask_hw, axis=1).copy()
            dfmap_hw = np.flip(dfmap_hw, axis=1).copy()

        # Random vertical flip
        if self.rng.rand() > 0.5:
            img_2hw = np.flip(img_2hw, axis=1).copy()  # flip H
            mask_hw = np.flip(mask_hw, axis=0).copy()
            dfmap_hw = np.flip(dfmap_hw, axis=0).copy()

        return img_2hw, mask_hw, dfmap_hw

    def __getitem__(self, idx):
        """
        Returns:
            kspace: (2, H, W) — full k-space (channels first)
            target: (2, H, W) — ground truth image (channels first)
            mask: (W,) or (n_spokes,) — undersampling mask (generated on-the-fly)
            implant_mask: (H, W) — binary implant mask (zeros if clean)
            dfmap: (H, W) — normalized dfmap (zeros if unavailable)
        """
        kspace, target, implant_mask, num_lines, dfmap = self.cache[idx]

        # Data augmentation: augment target image, then recompute full kspace
        # Only for Cartesian — radial kspace can't be recomputed via FFT
        if self.augment and self.data_type == 'cartesian':
            target_aug, implant_mask_aug, dfmap_aug = self._augment_image(target, implant_mask, dfmap)
            # Recompute full k-space from augmented image
            # target is (2, H, W) real/imag → complex → FFT → back to (2, H, W)
            img_complex = target_aug[0] + 1j * target_aug[1]  # (H, W)
            kspace_complex = np.fft.fftshift(
                np.fft.fft2(np.fft.ifftshift(img_complex))
            )
            kspace_aug = np.stack([kspace_complex.real, kspace_complex.imag], axis=0).astype(np.float32)
            kspace = kspace_aug
            target = target_aug
            implant_mask = implant_mask_aug
            dfmap = dfmap_aug

        # Generate random mask on-the-fly (different each epoch)
        af = self.rng.uniform(self.min_af, self.max_af)
        policy = self.rng.choice(self.mask_policies)
        mask = self.mask_generator(num_lines, af, self.initial_lines, self.rng, policy)

        return (
            torch.from_numpy(kspace),
            torch.from_numpy(target),
            torch.from_numpy(mask),
            torch.from_numpy(implant_mask),
            torch.from_numpy(dfmap),
        )


# =============================================================================
# Training Functions
# =============================================================================

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Compute PSNR and SSIM on magnitude images."""
    pred_mag = np.sqrt(pred[0] ** 2 + pred[1] ** 2)
    target_mag = np.sqrt(target[0] ** 2 + target[1] ** 2)

    # Normalize to [0, 1] for metrics
    data_max = target_mag.max()
    if data_max < 1e-8:
        return {'psnr': 0.0, 'ssim': 0.0}

    pred_norm = pred_mag / data_max
    target_norm = target_mag / data_max

    # PSNR
    mse = np.mean((pred_norm - target_norm) ** 2)
    psnr = -10.0 * np.log10(mse + 1e-10)

    # SSIM
    ssim_val = ssim(target_norm, pred_norm, data_range=1.0)

    return {'psnr': psnr, 'ssim': ssim_val}


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: 'MAVarNetLoss',
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
    data_type: str = 'cartesian',
    no_implant_mask: bool = False,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    loss_components = {'img': 0.0, 'ssim': 0.0, 'kspace': 0.0}
    num_batches = 0

    total_batches = len(dataloader)

    for batch_idx, batch in enumerate(dataloader):
        kspace, target, mask, implant_mask, _dfmap = [b.to(device) for b in batch]

        # Forward
        if no_implant_mask:
            imp_mask = None
        elif implant_mask.sum() > 0:
            imp_mask = implant_mask
        else:
            imp_mask = None

        if data_type == 'cartesian':
            pred = model(kspace, mask, imp_mask)
        else:
            pred = model(kspace, model.default_trajectory, mask, imp_mask)

        # Loss
        loss, loss_dict = loss_fn(pred, target, mask)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        for k in loss_components:
            loss_components[k] += loss_dict.get(k, 0.0)
        num_batches += 1

        if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
            print(f"  Batch {batch_idx+1}/{total_batches} | Loss: {loss.item():.4f}")

    avg = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
    avg['total'] = total_loss / max(num_batches, 1)
    return avg


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    data_type: str = 'cartesian',
    no_implant_mask: bool = False,
) -> Dict[str, float]:
    """Validate model."""
    model.eval()
    psnr_list = []
    ssim_list = []

    for batch in dataloader:
        kspace, target, mask, implant_mask, _dfmap = [b.to(device) for b in batch]

        if no_implant_mask:
            imp_mask = None
        elif implant_mask.sum() > 0:
            imp_mask = implant_mask
        else:
            imp_mask = None

        if data_type == 'cartesian':
            pred = model(kspace, mask, imp_mask)
        else:
            pred = model(kspace, model.default_trajectory, mask, imp_mask)

        # Compute metrics per sample
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        for i in range(pred_np.shape[0]):
            metrics = compute_metrics(pred_np[i], target_np[i])
            psnr_list.append(metrics['psnr'])
            ssim_list.append(metrics['ssim'])

    return {
        'psnr': np.mean(psnr_list) if psnr_list else 0.0,
        'ssim': np.mean(ssim_list) if ssim_list else 0.0,
        'psnr_std': np.std(psnr_list) if psnr_list else 0.0,
        'ssim_std': np.std(ssim_list) if ssim_list else 0.0,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    # Seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Device
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    device = torch.device(args.device)

    if args.device.startswith('cuda'):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Experiment directory
    if args.exp_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.exp_name = f'mavarnet_{args.data_type}_{args.mode}_{timestamp}'

    output_dir = os.path.join(args.output_dir, args.exp_name)
    if os.path.exists(output_dir) and not args.resume_from:
        suffix = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = f'{output_dir}_{suffix}'
        print(f"Output directory already exists, appending timestamp: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, cls=NumpyEncoder)

    # Handle flags
    # K-space loss uses Cartesian FFT — not valid for radial
    if args.data_type == 'radial' and args.lambda_k > 0:
        print(f"Note: --lambda_k forced to 0 for radial (k-space loss is Cartesian-only)")
        args.lambda_k = 0.0
    # Augmentation only works for Cartesian (radial kspace can't be recomputed via FFT)
    use_augment = args.augment and args.data_type == 'cartesian'

    print(f"\n{'='*60}")
    print("MA-VarNet Pretraining")
    print(f"{'='*60}")
    print(f"Data type: {args.data_type}")
    print(f"Mode: {args.mode}")
    print(f"VarNet U-Net: channels={args.varnet_channels}, levels={args.varnet_levels}")
    print(f"Cascades: {args.num_cascades}")
    print(f"Hidden channels: {args.hidden_channels}")
    print(f"Acceleration: {args.min_acceleration}x - {args.max_acceleration}x")
    if args.data_type == 'cartesian':
        print(f"ACS lines: {args.initial_lines}")
    print(f"Augmentation: {use_augment}{' (disabled for radial)' if args.data_type != 'cartesian' and args.augment else ''}")
    if args.post_unet:
        print(f"PostUNet: enabled (arch={args.post_unet_arch}, channels={args.post_unet_channels}, "
              f"residual={not args.post_unet_no_residual})")
        if args.pretrained_varnet:
            print(f"  Pretrained VarNet: {args.pretrained_varnet}")
            print(f"  Strategy: freeze VarNet, train PostUNets only")
    if args.no_implant_mask:
        print(f"Implant mask: DISABLED (vanilla baseline)")
    print(f"Loss weights: img={args.lambda_img}, ssim={args.lambda_ssim}, k={args.lambda_k}")
    print(f"Early stopping patience: {args.early_stop_patience}")
    print(f"Scheduler patience: 5 (ReduceLROnPlateau)")
    print(f"Warmup: 5 epochs (LR {args.lr/10:.1e} → {args.lr:.1e})")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Val freq: every {args.val_freq} epoch(s)")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # Create datasets
    print("Creating datasets...")
    train_dataset = MAVarNetPretrainDataset(
        csv_path=args.csv_path,
        split='train',
        mode=args.mode,
        data_type=args.data_type,
        num_edge_slices=args.num_edge_slices,
        min_acceleration=args.min_acceleration,
        max_acceleration=args.max_acceleration,
        initial_lines=args.initial_lines,
        seed=args.seed,
        augment=use_augment,
    )
    val_dataset = MAVarNetPretrainDataset(
        csv_path=args.csv_path,
        split='val',
        mode=args.mode,
        data_type=args.data_type,
        num_edge_slices=args.num_edge_slices,
        min_acceleration=args.min_acceleration,
        max_acceleration=args.max_acceleration,
        initial_lines=args.initial_lines,
        seed=args.seed + 1,
        augment=False,  # Never augment validation
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create model — infer radial dims from dataset if available
    radial_kwargs = {}
    if args.data_type != 'cartesian' and train_dataset.n_spokes is not None:
        radial_kwargs = dict(
            im_size=train_dataset.im_size,
            n_spokes=train_dataset.n_spokes,
            n_samples=train_dataset.n_samples,
        )
    model = get_ma_varnet(
        data_type=args.data_type,
        num_cascades=args.num_cascades,
        hidden_channels=args.hidden_channels,
        init_lambda=args.init_lambda,
        cg_iters=args.cg_iters,
        backbone='varnet',
        varnet_channels=args.varnet_channels,
        varnet_levels=args.varnet_levels,
        post_unet=args.post_unet,
        post_unet_channels=args.post_unet_channels,
        post_unet_no_residual=args.post_unet_no_residual,
        post_unet_arch=args.post_unet_arch,
        **radial_kwargs,
    ).to(device)

    # Set actual data trajectory for radial models (replaces synthetic default)
    if args.data_type != 'cartesian' and hasattr(model, 'set_data_trajectory'):
        data_traj = train_dataset.dataset.get_trajectory()
        if data_traj is not None:
            model.set_data_trajectory(data_traj)
            print(f"Set data trajectory from dataset: {data_traj.shape}")
        else:
            print("WARNING: No trajectory found in dataset, using synthetic default")

    # Load pretrained VarNet and freeze (only PostUNets trainable)
    if args.pretrained_varnet:
        assert args.post_unet, "--pretrained_varnet requires --post_unet"
        print(f"\nLoading pretrained VarNet: {args.pretrained_varnet}")
        ckpt = torch.load(args.pretrained_varnet, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(
            migrate_state_dict(ckpt['model_state_dict']), strict=False)
        print(f"  Loaded: {len(ckpt['model_state_dict']) - len(unexpected)} matched, "
              f"{len(missing)} new (PostUNet), {len(unexpected)} skipped")
        if args.no_freeze:
            print(f"  --no_freeze: all parameters trainable (joint fine-tuning)")
        else:
            # Freeze everything except PostUNets
            for name, param in model.named_parameters():
                if not name.startswith('post_unets'):
                    param.requires_grad = False
            frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Frozen: {frozen:,} | Trainable: {trainable:,} (PostUNet only)")

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {type(model).__name__}, {num_params:,} parameters ({trainable_params_count:,} trainable)")

    # Loss
    loss_fn = MAVarNetLoss(
        lambda_img=args.lambda_img,
        lambda_ssim=args.lambda_ssim,
        lambda_k=args.lambda_k,
    )

    # Optimizer and scheduler (only trainable params — all params if no freezing)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay,
    )
    # Store initial LR for warmup
    for pg in optimizer.param_groups:
        pg['initial_lr'] = pg['lr']
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5,
    )

    # Resume
    start_epoch = 0
    best_ssim = 0.0
    if args.resume_from:
        print(f"Resuming from: {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(migrate_state_dict(checkpoint['model_state_dict']), strict=False)
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_ssim = checkpoint.get('val_ssim', 0.0)
        print(f"Resumed at epoch {start_epoch}, best SSIM: {best_ssim:.4f}")

    # Warmup scheduler: linearly ramp LR from target/10 to target over first 5 epochs
    warmup_epochs = 5

    # Training loop
    logs = []
    epochs_no_improve = 0
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        # Warmup: linearly ramp each param group from target/10 to target
        if epoch < warmup_epochs:
            progress = (epoch + 1) / warmup_epochs
            for pg in optimizer.param_groups:
                target_lr = pg['initial_lr']
                pg['lr'] = (target_lr / 10.0) + (target_lr - target_lr / 10.0) * progress

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device,
            grad_clip=args.grad_clip, data_type=args.data_type,
            no_implant_mask=args.no_implant_mask,
        )
        epoch_time = time.time() - t0

        log_entry = {
            'epoch': epoch,
            'train_loss': train_metrics['total'],
            'train_img': train_metrics['img'],
            'train_ssim_loss': train_metrics['ssim'],
            'train_kspace': train_metrics['kspace'],
            'lr': optimizer.param_groups[0]['lr'],
            'epoch_time': epoch_time,
        }

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Loss: {train_metrics['total']:.4f} "
              f"(img={train_metrics['img']:.4f}, ssim={train_metrics['ssim']:.4f}, "
              f"k={train_metrics['kspace']:.4f}) | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
              f"Time: {epoch_time:.1f}s")

        # Validate
        if (epoch + 1) % args.val_freq == 0 or epoch == args.epochs - 1:
            val_metrics = validate(model, val_loader, device, data_type=args.data_type,
                                    no_implant_mask=args.no_implant_mask)
            log_entry.update({
                'val_psnr': val_metrics['psnr'],
                'val_ssim': val_metrics['ssim'],
                'val_psnr_std': val_metrics['psnr_std'],
                'val_ssim_std': val_metrics['ssim_std'],
            })

            print(f"  Val PSNR: {val_metrics['psnr']:.2f} +/- {val_metrics['psnr_std']:.2f} | "
                  f"Val SSIM: {val_metrics['ssim']:.4f} +/- {val_metrics['ssim_std']:.4f}")

            # Only step scheduler after warmup
            if epoch >= warmup_epochs:
                scheduler.step(val_metrics['ssim'])

            # Save best
            if val_metrics['ssim'] > best_ssim:
                best_ssim = val_metrics['ssim']
                epochs_no_improve = 0
                save_checkpoint(model, optimizer, epoch, val_metrics, args, output_dir, 'best_model.pt')
                print(f"  New best model! SSIM: {best_ssim:.4f}")
            else:
                epochs_no_improve += 1
                print(f"  No improvement for {epochs_no_improve} val epochs "
                      f"(patience: {args.early_stop_patience})")

            # Early stopping
            if epochs_no_improve >= args.early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {epochs_no_improve} validation epochs)")
                logs.append(log_entry)
                break

        logs.append(log_entry)

        # Periodic checkpoint
        if (epoch + 1) % 20 == 0:
            save_checkpoint(model, optimizer, epoch, {}, args, output_dir, f'checkpoint_epoch{epoch+1}.pt')

    # Final save
    save_checkpoint(model, optimizer, args.epochs - 1, {}, args, output_dir, 'final_model.pt')

    # Save logs
    with open(os.path.join(output_dir, 'training_log.json'), 'w') as f:
        json.dump(logs, f, indent=2, cls=NumpyEncoder)

    print(f"\n{'='*60}")
    print("Pretraining Complete!")
    print(f"Best validation SSIM: {best_ssim:.4f}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")


def save_checkpoint(model, optimizer, epoch, val_metrics, args, output_dir, filename):
    """Save model checkpoint."""
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'val_ssim': val_metrics.get('ssim', 0.0),
        'val_psnr': val_metrics.get('psnr', 0.0),
        'config': {
            'data_type': args.data_type,
            'num_cascades': args.num_cascades,
            'hidden_channels': args.hidden_channels,
            'init_lambda': args.init_lambda,
            'cg_iters': args.cg_iters,
            'mode': args.mode,
            'no_implant_mask': args.no_implant_mask,
            'backbone': 'varnet',
            'varnet_channels': args.varnet_channels,
            'varnet_levels': args.varnet_levels,
            'post_unet': args.post_unet,
            'post_unet_channels': args.post_unet_channels,
            'post_unet_no_residual': getattr(args, 'post_unet_no_residual', False),
            'post_unet_arch': getattr(args, 'post_unet_arch', 'unet'),
        },
    }, os.path.join(output_dir, filename))


if __name__ == '__main__':
    main()
