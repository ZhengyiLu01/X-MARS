# Copyright (c) 2024
# TSE Environment for Active MRI Acquisition

"""
TSE Environment for Active MRI Acquisition
==========================================
Gym-like environment for active MRI k-space acquisition with TSE data.

Supports two data types:
    - 'cartesian': Standard Cartesian k-space (default)
    - 'radial': Radial k-space with spoke-based sampling

Supports three experiment modes:
    - 'clean': Clean input, clean target (baseline)
    - 'metal': Metal input, metal target
    - 'mar': Metal input, clean target (Metal Artifact Reduction)

Cartesian K-space dimensions:
    - Shape: (readout, phase_encode) = (400, 200)
    - Action space: Select which phase encoding line to acquire (0-199)

Radial K-space dimensions:
    - Shape: (n_spokes, n_samples) = (200, 400)
    - Action space: Select which spoke to acquire (0-199)
"""

import functools
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

# Suppress mrinufft coordinate rescaling warnings (harmless, just informational)
warnings.filterwarnings('ignore', module='mrinufft._utils')

import numpy as np
import torch
import torch.utils.data
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric

from tse_dataloader import TSEDataset, RadialTSEDataset, create_tse_datasets, void_transform
# mar_unet is imported lazily in _load_mar_network() to avoid hard dependency

# Optional NUFFT imports for radial reconstruction
try:
    from mrinufft import get_operator
    from mrinufft.trajectories import initialize_2D_radial
    NUFFT_AVAILABLE = True
except ImportError:
    NUFFT_AVAILABLE = False

# GPU-accelerated NUFFT (cufinufft) - much faster than CPU finufft
try:
    import cufinufft
    CUFINUFFT_AVAILABLE = True
except ImportError:
    CUFINUFFT_AVAILABLE = False


class CyclicSampler(torch.utils.data.Sampler):
    """Cyclic sampler for infinite iteration over dataset."""

    def __init__(
        self,
        data_source,
        order: Optional[Sequence] = None,
        loops: int = 1,
    ):
        super().__init__(data_source)
        assert loops > 0
        self.data_source = data_source
        self.order = order if order is not None else range(len(self.data_source))
        self.loops = loops

    def __iter__(self):
        for _ in range(self.loops):
            for j in self.order:
                yield j

    def __len__(self):
        return len(self.data_source) * self.loops


def _env_collate_fn(batch):
    """Collate function for environment data loader."""
    ret = []
    for i in range(6):  # kspace, mask, target, attrs, fname, slice_id
        ret.append([item[i] for item in batch])
    return tuple(ret)


class DataHandler:
    """Handles data loading with cyclic iteration."""

    def __init__(
        self,
        data_source: torch.utils.data.Dataset,
        seed: Optional[int],
        batch_size: int = 1,
        loops: int = 1,
        collate_fn: Optional[Callable] = None,
    ):
        self._batch_size = batch_size
        self._loops = loops
        self._collate_fn = collate_fn
        self._data_source = data_source
        self._order = None  # Track shuffled order
        self._position = 0  # Track current position in order
        self._init_impl(data_source, seed, batch_size, loops, collate_fn)

    def _init_impl(
        self,
        data_source: torch.utils.data.Dataset,
        seed: Optional[int],
        batch_size: int,
        loops: int,
        collate_fn: Optional[Callable],
    ):
        rng = np.random.RandomState(seed)
        self._order = rng.permutation(len(data_source))
        self._position = 0
        sampler = CyclicSampler(data_source, self._order, loops=loops)

        if collate_fn:
            self._data_loader = torch.utils.data.DataLoader(
                data_source,
                batch_size=batch_size,
                sampler=sampler,
                collate_fn=collate_fn,
            )
        else:
            self._data_loader = torch.utils.data.DataLoader(
                data_source, batch_size=batch_size, sampler=sampler
            )
        self._iter = iter(self._data_loader)

    def reset(self):
        self._iter = iter(self._data_loader)
        self._position = 0

    def __iter__(self):
        return self._iter

    def __next__(self):
        data = next(self._iter)
        self._position += self._batch_size
        return data

    def __len__(self):
        return len(self._data_source)

    def get_current_dataset_indices(self) -> List[int]:
        """Get the dataset indices for the most recently loaded batch."""
        # Position was incremented after loading, so subtract batch_size
        start = self._position - self._batch_size
        end = self._position
        # Handle wraparound for cyclic sampler
        indices = []
        for i in range(start, end):
            idx = i % len(self._order)
            indices.append(int(self._order[idx]))
        return indices

    def seed(self, seed: int):
        self._init_impl(
            self._data_loader.dataset,
            seed,
            self._batch_size,
            self._loops,
            self._collate_fn,
        )


class TSEEnv:
    """
    Gym-like environment for active MRI k-space acquisition with TSE data.

    Supports two data types:
        - 'cartesian': Standard Cartesian k-space (default)
        - 'radial': Radial k-space with spoke-based sampling

    Supports three experiment modes:
        - 'clean': Clean input → Clean target (baseline, no artifacts)
        - 'metal': Metal input → Metal target (with artifacts)
        - 'mar': Metal input → Clean target (Metal Artifact Reduction)

    Args:
        csv_path: Path to dataset_split.csv
        mode: 'clean', 'metal', or 'mar'
        data_type: 'cartesian' (default) or 'radial'
        radial_data_dir: Directory containing radial k-space data (required if data_type='radial')
        num_parallel_episodes: Number of images processed simultaneously
        budget: Maximum number of acquisition steps per episode
        seed: Random seed
        num_edge_slices: Number of edge slices to remove from each subject
        initial_num_lines: Number of center lines/spokes to acquire initially
        device: Device for computations ('cpu' or 'cuda')
        use_masked_loss: If True, exclude implant regions when computing metrics (for MAR mode)
        normalize_score: If True, normalize images to [0,1] before computing metrics (default: True)
        mar_network_path: Optional path to pre-trained MAR U-Net checkpoint.
        trainable_mar: If True, MAR network gradients are enabled for end-to-end training.
        ma_varnet_path: Optional path to pre-trained MA-VarNet checkpoint.
        trainable_ma_varnet: If True, VarNet gradients are enabled for co-training.
    """

    _num_loops_train_data = 100000

    # Default reward scales to normalize rewards to similar magnitude
    # Target: mean episode reward ~5-10 for stable PPO training
    DEFAULT_REWARD_SCALES = {
        'ssim': 50.0,    # SSIM: step improvement ~0.002-0.004 -> reward ~5-7 per episode
        'psnr': 0.5,     # PSNR: step improvement ~0.1-1.0 -> reward ~0.05-0.5
        'mse': 10000.0,  # MSE: step improvement ~0.0001-0.001 -> reward ~0.1-1.0
        'nmse': 20.0,    # NMSE: step improvement ~0.005-0.01 -> reward ~5-8 per episode (reduced from 100)
        'combined_ssim_nmse': 1.0,  # Combined metric, scaling handled internally
    }

    def __init__(
        self,
        csv_path: str,
        mode: str = 'clean',
        data_type: str = 'cartesian',
        num_parallel_episodes: int = 1,
        budget: Optional[int] = None,
        seed: Optional[int] = None,
        num_edge_slices: int = 2,
        initial_num_lines: int = 16,
        device: str = 'cpu',
        use_masked_loss: bool = True,
        normalize_score: bool = True,
        reward_metric: str = 'ssim',
        reward_scale: Optional[float] = None,
        mar_network_path: Optional[str] = None,
        trainable_mar: bool = False,
        ma_varnet_path: Optional[str] = None,
        e2e_varnet_path: Optional[str] = None,
        fi_varnet_path: Optional[str] = None,
        trainable_ma_varnet: bool = False,
        unfreeze_varnet_backbone: bool = False,
    ):
        assert mode in ['clean', 'metal', 'mar'], f"Invalid mode: {mode}"
        assert data_type in ['cartesian', 'radial'], f"Invalid data_type: {data_type}"
        assert reward_metric in ['ssim', 'psnr', 'mse', 'nmse', 'combined_ssim_nmse'], f"Invalid reward_metric: {reward_metric}"

        if data_type == 'radial' and not NUFFT_AVAILABLE:
            raise ImportError("mri-nufft is required for radial data. Install with: pip install mri-nufft")

        self.csv_path = csv_path
        self.mode = mode
        self.data_type = data_type
        self.num_parallel_episodes = num_parallel_episodes
        self.budget = budget
        self._seed = seed
        self._rng = np.random.RandomState(seed)
        self.num_edge_slices = num_edge_slices
        self.initial_num_lines = initial_num_lines
        self._device = torch.device(device)
        self.use_masked_loss = use_masked_loss
        self.normalize_score = normalize_score

        # Reward configuration
        self.reward_metric = reward_metric
        self.reward_scale = reward_scale if reward_scale is not None else self.DEFAULT_REWARD_SCALES[reward_metric]

        # MAR network configuration
        self.mar_network_path = mar_network_path
        self._mar_network = None
        self._use_mar_network = mar_network_path is not None and mode in ['metal', 'mar']
        self._trainable_mar = trainable_mar

        if self._use_mar_network:
            self._load_mar_network(mar_network_path, trainable=trainable_mar)

        # MA-VarNet / E2E-VarNet / FI-VarNet configuration
        self._ma_varnet = None
        self._ma_varnet_model_type = None  # 'ma_varnet', 'e2e_varnet', or 'fi_varnet'
        self._use_ma_varnet = (ma_varnet_path is not None or
                               e2e_varnet_path is not None or
                               fi_varnet_path is not None)
        self._trainable_ma_varnet = trainable_ma_varnet

        if ma_varnet_path is not None:
            self._load_ma_varnet(ma_varnet_path, trainable=trainable_ma_varnet,
                                 unfreeze_backbone=unfreeze_varnet_backbone)
        elif e2e_varnet_path is not None:
            self._load_e2e_varnet(e2e_varnet_path, trainable=trainable_ma_varnet)
        elif fi_varnet_path is not None:
            self._load_fi_varnet(fi_varnet_path, trainable=trainable_ma_varnet)

        # Always load implant masks in metal/mar modes (needed for MA-VarNet DC weighting
        # and masked loss computation)
        self._load_implant_mask = mode in ['metal', 'mar']

        # Initialize NUFFT-related attributes BEFORE data handlers
        self._nufft_op = None
        self._trajectory = None

        # Initialize datasets and handlers (will set _trajectory for radial)
        self._setup_data_handlers()

        # Get k-space dimensions from dataset
        self.kspace_height, self.kspace_width = self._get_kspace_shape()

        # For radial data, set up NUFFT operator (after trajectory is loaded)
        if self.data_type == 'radial':
            self._setup_nufft_operator()

        # Set data trajectory on MA-VarNet now that _trajectory is available
        if self._ma_varnet is not None and self.data_type == 'radial':
            if hasattr(self._ma_varnet, 'set_data_trajectory') and self._trajectory is not None:
                self._ma_varnet.set_data_trajectory(self._trajectory)
                print(f"  Set MA-VarNet data trajectory: {self._trajectory.shape}")

        # Aliases for clarity (both cartesian and radial have 200 actions)
        if self.data_type == 'cartesian':
            self.readout_size = self.kspace_height      # 400 - always fully sampled
            self.phase_encode_size = self.kspace_width  # 200 - action space size
            # Reconstruction dimensions (same as k-space for Cartesian)
            self.recon_height = self.kspace_height      # 400
            self.recon_width = self.kspace_width        # 200
        else:  # radial
            self.num_spokes = self.kspace_height        # 200 - action space size
            self.num_samples = self.kspace_width        # 400 - samples per spoke
            self.phase_encode_size = self.num_spokes    # 200 - unified action space
            self.readout_size = self.num_samples        # 400 - for compatibility
            # Reconstruction dimensions (different from k-space for radial)
            self.recon_height = 400                     # NUFFT output height
            self.recon_width = 200                      # NUFFT output width

        # Environment state
        self._current_data_handler: DataHandler = self._train_data_handler
        self._current_k_space: List[np.ndarray] = None
        self._current_ground_truth: torch.Tensor = None
        self._current_mask: torch.Tensor = None
        self._current_score: Dict[str, np.ndarray] = None
        self._current_reconstruction: np.ndarray = None
        self._current_implant_masks: List[np.ndarray] = None  # Implant masks for current batch
        self._did_reset = False
        self._steps_since_reset = 0

        # Track sampling history for analysis
        self._sampling_history: List[List[int]] = []

        if self.use_masked_loss:
            print(f"Masked loss enabled: Implant regions will be excluded from metric computation")
        print(f"Reward metric: {self.reward_metric}, scale: {self.reward_scale}")
        if self._use_mar_network:
            print(f"MAR network enabled: {mar_network_path}")

    def _setup_data_handlers(self):
        """Initialize data handlers for train/val/test."""
        train_data, val_data, test_data = create_tse_datasets(
            self.csv_path,
            mode=self.mode,
            transform=void_transform,
            num_edge_slices=self.num_edge_slices,
            load_implant_mask=self._load_implant_mask,
            data_type=self.data_type,
        )

        self._train_data_handler = DataHandler(
            train_data,
            self._seed,
            batch_size=self.num_parallel_episodes,
            loops=self._num_loops_train_data,
            collate_fn=_env_collate_fn,
        )
        self._val_data_handler = DataHandler(
            val_data,
            self._seed + 1 if self._seed else None,
            batch_size=self.num_parallel_episodes,
            loops=1,
            collate_fn=_env_collate_fn,
        )
        self._test_data_handler = DataHandler(
            test_data,
            self._seed + 2 if self._seed else None,
            batch_size=self.num_parallel_episodes,
            loops=1,
            collate_fn=_env_collate_fn,
        )

        # Store trajectory from radial dataset (try train, then test, then val)
        if self.data_type == 'radial':
            for ds in [train_data, test_data, val_data]:
                traj = ds.get_trajectory()
                if traj is not None:
                    self._trajectory = traj
                    break

    def _setup_nufft_operator(self):
        """Initialize NUFFT settings for radial reconstruction."""
        if not NUFFT_AVAILABLE:
            raise ImportError("mri-nufft is required for radial reconstruction")

        # Get trajectory from dataset
        if self._trajectory is None:
            raise ValueError("Trajectory not loaded. Ensure radial dataset is initialized first.")

        print(f"Setting up radial NUFFT fallback (used when no VarNet is loaded)...")
        print(f"  Trajectory shape: {self._trajectory.shape}")

        # NUFFT output dimensions - directly (400, 200) to match Cartesian
        nufft_height = 400
        nufft_width = 200

        # Check if GPU-accelerated cufinufft is available
        use_gpu = CUFINUFFT_AVAILABLE and torch.cuda.is_available()
        if use_gpu:
            print(f"  Fallback backend: cufinufft (GPU-accelerated)")
        else:
            print(f"  Fallback backend: finufft (CPU)")

        if self._use_ma_varnet:
            print(f"  Note: VarNet is loaded — reconstruction uses torchkbnufft (GPU), not this fallback")

        print(f"  NUFFT output shape: ({nufft_height}, {nufft_width}) - matches Cartesian directly")

    def _load_mar_network(self, checkpoint_path: str, trainable: bool = False):
        """
        Load pre-trained MAR U-Net from checkpoint.

        Requires mar_unet module to be available.

        Args:
            checkpoint_path: Path to checkpoint file (.pt)
            trainable: If True, enable gradients for end-to-end training
        """
        from mar_unet import get_mar_unet

        print(f"Loading MAR network from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self._device, weights_only=False)

        # Get model config from checkpoint
        config = checkpoint.get('config', {})
        model_type = config.get('model_type', 'small')
        base_features = config.get('base_features', 32)
        residual = config.get('residual', True)

        # Create model
        self._mar_network = get_mar_unet(
            model_type=model_type,
            in_channels=1,
            out_channels=1,
            base_features=base_features,
            residual=residual
        ).to(self._device)

        # Load weights
        self._mar_network.load_state_dict(checkpoint['model_state_dict'])

        if trainable:
            # Enable gradients for end-to-end training
            self._mar_network.train()
            for param in self._mar_network.parameters():
                param.requires_grad = True
            print(f"MAR network: TRAINABLE mode (gradients enabled)")
        else:
            # Freeze weights (no training during RL)
            self._mar_network.eval()
            for param in self._mar_network.parameters():
                param.requires_grad = False
            print(f"MAR network: FROZEN mode (gradients disabled)")

        num_params = sum(p.numel() for p in self._mar_network.parameters())
        print(f"MAR network loaded: {model_type}, {num_params:,} parameters")
        if 'val_ssim' in checkpoint:
            print(f"  Checkpoint validation SSIM: {checkpoint['val_ssim']:.4f}")

    def _load_ma_varnet(self, checkpoint_path: str, trainable: bool = False,
                         unfreeze_backbone: bool = False):
        """
        Load pre-trained MA-VarNet from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file (.pt)
            trainable: If True, enable gradients for co-training
            unfreeze_backbone: If True, also unfreeze VarNet backbone (default: PostUNet only)
        """
        from ma_varnet import get_ma_varnet, migrate_state_dict

        print(f"Loading MA-VarNet from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self._device, weights_only=False)
        config = checkpoint.get('config', {})

        self._ma_varnet = get_ma_varnet(
            data_type=config.get('data_type', self.data_type),
            num_cascades=config.get('num_cascades', 6),
            hidden_channels=config.get('hidden_channels', 64),
            init_lambda=config.get('init_lambda', 0.1),
            cg_iters=config.get('cg_iters', 5),
            backbone=config.get('backbone', 'varnet'),
            varnet_channels=config.get('varnet_channels', 30),
            varnet_levels=config.get('varnet_levels', 2),
            post_unet=config.get('post_unet', False),
            post_unet_channels=config.get('post_unet_channels', 32),
            post_unet_no_residual=config.get('post_unet_no_residual', False),
            post_unet_arch=config.get('post_unet_arch', 'unet'),
        ).to(self._device)

        self._ma_varnet.load_state_dict(migrate_state_dict(checkpoint['model_state_dict']), strict=False)
        self._ma_varnet_model_type = 'ma_varnet'
        self._ma_varnet_config = config  # Preserve original config for re-saving

        if trainable:
            if unfreeze_backbone:
                # Unfreeze everything
                self._ma_varnet.train()
                for param in self._ma_varnet.parameters():
                    param.requires_grad = True
                total = sum(p.numel() for p in self._ma_varnet.parameters())
                print(f"MA-VarNet: FULLY TRAINABLE ({total:,} params)")
            else:
                # Freeze backbone (cascades), only unfreeze PostUNets
                for param in self._ma_varnet.parameters():
                    param.requires_grad = False
                trainable_count = 0
                if self._ma_varnet.post_unet_enabled and hasattr(self._ma_varnet, 'post_unets'):
                    self._ma_varnet.train()
                    for param in self._ma_varnet.post_unets.parameters():
                        param.requires_grad = True
                        trainable_count += param.numel()
                    print(f"MA-VarNet: TRAINABLE PostUNet only ({trainable_count:,} params), backbone FROZEN")
                else:
                    self._ma_varnet.eval()
                    print(f"MA-VarNet: No PostUNet found, entire model FROZEN")
        else:
            self._ma_varnet.eval()
            for param in self._ma_varnet.parameters():
                param.requires_grad = False
            print(f"MA-VarNet: FROZEN mode (gradients disabled)")

        # Note: radial trajectory is set later in __init__ after _setup_data_handlers(),
        # because _trajectory is not yet available at this point.

        num_params = sum(p.numel() for p in self._ma_varnet.parameters())
        print(f"MA-VarNet loaded: {config.get('data_type', self.data_type)}, "
              f"{config.get('num_cascades', 6)} cascades, {num_params:,} parameters")
        if 'val_ssim' in checkpoint:
            print(f"  Checkpoint validation SSIM: {checkpoint['val_ssim']:.4f}")

    def _load_e2e_varnet(self, checkpoint_path: str, trainable: bool = False):
        """
        Load pre-trained E2E-VarNet from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file (.pt)
            trainable: If True, enable gradients for co-training
        """
        print(f"Loading E2E-VarNet from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self._device, weights_only=False)
        config = checkpoint.get('config', {})
        data_type = config.get('data_type', 'cartesian')

        if data_type != 'cartesian':
            from baselines.e2e_varnet import RadialE2EVarNet
            im_size = tuple(config.get('im_size', [400, 200]))
            n_spokes = config.get('n_spokes', 200)
            n_samples = config.get('n_samples', 400)
            self._ma_varnet = RadialE2EVarNet(
                num_cascades=config.get('num_cascades', 12),
                chans=config.get('chans', 18),
                pools=config.get('pools', 4),
                im_size=im_size,
                n_spokes=n_spokes,
                n_samples=n_samples,
            ).to(self._device)
            print(f"  Radial E2E-VarNet: im_size={im_size}, n_spokes={n_spokes}, n_samples={n_samples}")
        else:
            from baselines.e2e_varnet import E2EVarNet
            self._ma_varnet = E2EVarNet(
                num_cascades=config.get('num_cascades', 12),
                chans=config.get('chans', 18),
                pools=config.get('pools', 4),
            ).to(self._device)

        self._ma_varnet.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self._ma_varnet_model_type = 'e2e_varnet'
        self._ma_varnet_config = config

        if trainable:
            self._ma_varnet.train()
            for param in self._ma_varnet.parameters():
                param.requires_grad = True
            print(f"E2E-VarNet: TRAINABLE mode (gradients enabled)")
        else:
            self._ma_varnet.eval()
            for param in self._ma_varnet.parameters():
                param.requires_grad = False
            print(f"E2E-VarNet: FROZEN mode (gradients disabled)")

        num_params = sum(p.numel() for p in self._ma_varnet.parameters())
        print(f"E2E-VarNet loaded: {config.get('num_cascades', 12)} cascades, {num_params:,} parameters")
        if 'val_ssim' in checkpoint:
            print(f"  Checkpoint validation SSIM: {checkpoint['val_ssim']:.4f}")

    def _load_fi_varnet(self, checkpoint_path: str, trainable: bool = False):
        """
        Load pre-trained FI-VarNet from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file (.pt)
            trainable: If True, enable gradients for co-training
        """
        print(f"Loading FI-VarNet from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self._device, weights_only=False)
        config = checkpoint.get('config', {})
        data_type = config.get('data_type', 'cartesian')

        if data_type != 'cartesian':
            from baselines.fi_varnet import RadialFIVarNet
            im_size = tuple(config.get('im_size', [400, 200]))
            n_spokes = config.get('n_spokes', 200)
            n_samples = config.get('n_samples', 400)
            self._ma_varnet = RadialFIVarNet(
                num_cascades=config.get('num_cascades', 12),
                feat_cascades=config.get('feat_cascades', 6),
                feat_chans=config.get('feat_chans', 32),
                chans=config.get('chans', 18),
                pools=config.get('pools', 4),
                im_size=im_size,
                n_spokes=n_spokes,
                n_samples=n_samples,
            ).to(self._device)
            print(f"  Radial FI-VarNet: im_size={im_size}, n_spokes={n_spokes}, n_samples={n_samples}")
        else:
            from baselines.fi_varnet import FIVarNet
            self._ma_varnet = FIVarNet(
                num_cascades=config.get('num_cascades', 12),
                feat_cascades=config.get('feat_cascades', 6),
                feat_chans=config.get('feat_chans', 32),
                chans=config.get('chans', 18),
                pools=config.get('pools', 4),
            ).to(self._device)

        self._ma_varnet.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self._ma_varnet_model_type = 'fi_varnet'
        self._ma_varnet_config = config

        if trainable:
            self._ma_varnet.train()
            for param in self._ma_varnet.parameters():
                param.requires_grad = True
            print(f"FI-VarNet: TRAINABLE mode (gradients enabled)")
        else:
            self._ma_varnet.eval()
            for param in self._ma_varnet.parameters():
                param.requires_grad = False
            print(f"FI-VarNet: FROZEN mode (gradients disabled)")

        num_params = sum(p.numel() for p in self._ma_varnet.parameters())
        print(f"FI-VarNet loaded: {config.get('num_cascades', 12)} cascades, "
              f"{config.get('feat_cascades', 6)} feature cascades, {num_params:,} parameters")
        if 'val_ssim' in checkpoint:
            print(f"  Checkpoint validation SSIM: {checkpoint['val_ssim']:.4f}")

    def _reconstruct_ma_varnet(
        self,
        kspace_list: List[np.ndarray],
        mask: torch.Tensor,
    ) -> np.ndarray:
        """
        Reconstruct using MA-VarNet (replaces both simple recon and MAR).

        Args:
            kspace_list: List of k-space arrays
                - Cartesian: (readout, phase_encode, 2)
                - Radial: (n_spokes, n_samples, 2)
            mask: Acquisition mask (batch, num_actions)

        Returns:
            Reconstructed images (batch, H, W, 2)
        """
        # Stack k-space and convert to channels-first tensor: (B, 2, H, W)
        kspace_np = np.stack(kspace_list)  # (B, H, W, 2)
        kspace_tensor = torch.from_numpy(kspace_np).permute(0, 3, 1, 2).float().to(self._device)
        mask_tensor = mask.float().to(self._device)

        # Build implant mask tensor
        implant_mask_tensor = None
        if self._current_implant_masks and any(m is not None for m in self._current_implant_masks):
            masks_list = []
            for m in self._current_implant_masks:
                if m is not None:
                    masks_list.append(torch.from_numpy(m).float())
                else:
                    masks_list.append(torch.zeros(self.recon_height, self.recon_width))
            implant_mask_tensor = torch.stack(masks_list).to(self._device)

        # Always use no_grad for env reconstruction (observation only).
        # Gradients for co-training are computed separately in update_ma_varnet().
        with torch.no_grad():
            if self._ma_varnet_model_type == 'ma_varnet':
                # MA-VarNet takes implant_mask as third argument
                if self.data_type == 'cartesian':
                    x_out = self._ma_varnet(kspace_tensor, mask_tensor, implant_mask_tensor)
                else:
                    # Radial: pass trajectory and spoke mask
                    trajectory = self._ma_varnet.default_trajectory.to(self._device)
                    x_out = self._ma_varnet(kspace_tensor, trajectory, mask_tensor, implant_mask_tensor)
            else:
                # E2E-VarNet and FI-VarNet
                if self.data_type != 'cartesian' and hasattr(self._ma_varnet, 'default_trajectory'):
                    # Radial: forward(kspace, trajectory, spoke_mask)
                    trajectory = self._ma_varnet.default_trajectory.to(self._device)
                    x_out = self._ma_varnet(kspace_tensor, trajectory, mask_tensor)
                else:
                    # Cartesian: forward(kspace, mask)
                    x_out = self._ma_varnet(kspace_tensor, mask_tensor)

        # Convert back to (B, H, W, 2) numpy
        result = x_out.permute(0, 2, 3, 1).cpu().detach().numpy().astype(np.float32)
        return result

    def get_ma_varnet(self) -> Optional[torch.nn.Module]:
        """Get the MA-VarNet model (for co-training access)."""
        return self._ma_varnet

    def get_ma_varnet_config(self) -> dict:
        """Get the original checkpoint config for MA-VarNet (for re-saving)."""
        return getattr(self, '_ma_varnet_config', {})

    def is_ma_varnet_trainable(self) -> bool:
        """Check if MA-VarNet is trainable."""
        return self._trainable_ma_varnet and self._ma_varnet is not None

    def _apply_mar_network(self, reconstruction: np.ndarray) -> np.ndarray:
        """
        Apply MAR network to remove metal artifacts from reconstruction.

        Args:
            reconstruction: Reconstructed images (batch, H, W, 2) with real/imag channels

        Returns:
            MAR-corrected images (batch, H, W, 2)
        """
        if self._mar_network is None:
            return reconstruction

        batch_size = reconstruction.shape[0]

        # Compute magnitude images
        recon_mag = np.sqrt(reconstruction[..., 0]**2 + reconstruction[..., 1]**2)

        # Normalize to [0, 1] for each sample
        corrected_mag = np.zeros_like(recon_mag)

        # Use context manager based on trainable_mar flag
        context = torch.enable_grad() if self._trainable_mar else torch.no_grad()

        with context:
            for i in range(batch_size):
                img = recon_mag[i]
                img_max = img.max() + 1e-8
                img_norm = img / img_max

                # Convert to tensor: [1, 1, H, W]
                img_tensor = torch.from_numpy(img_norm).float().unsqueeze(0).unsqueeze(0).to(self._device)

                # Apply MAR network
                output = self._mar_network(img_tensor)

                # Convert back to numpy and denormalize
                output_np = output.squeeze().cpu().detach().numpy()
                corrected_mag[i] = output_np * img_max

        # Convert magnitude back to complex (keep original phase)
        phase = np.arctan2(reconstruction[..., 1], reconstruction[..., 0])
        corrected_real = corrected_mag * np.cos(phase)
        corrected_imag = corrected_mag * np.sin(phase)

        corrected = np.stack([corrected_real, corrected_imag], axis=-1).astype(np.float32)
        return corrected

    def _get_kspace_shape(self) -> Tuple[int, int]:
        """
        Get k-space dimensions from dataset.

        Returns:
            (readout_size, phase_encode_size) = (400, 200)
        """
        # Try to find a non-empty dataset to get kspace shape
        for handler in [self._train_data_handler, self._val_data_handler, self._test_data_handler]:
            dataset = handler._data_loader.dataset
            if len(dataset) > 0:
                if hasattr(dataset, 'kspace_shape') and dataset.kspace_shape is not None:
                    return dataset.kspace_shape
                sample = dataset[0]
                kspace = sample[0]  # (readout, phase_encode, 2)
                return kspace.shape[0], kspace.shape[1]
        raise ValueError("All datasets (train, val, test) are empty. Cannot determine kspace shape.")

    def _create_initial_mask(self, batch_size: int) -> torch.Tensor:
        """
        Create initial acquisition mask.

        For Cartesian: Acquires center phase-encoding lines (low frequencies).
        For Radial: Acquires evenly distributed spokes (golden angle-like).

        The mask has shape (batch_size, num_actions).
        """
        if self.data_type == 'cartesian':
            # Cartesian: acquire center phase-encoding lines
            mask = torch.zeros(batch_size, self.kspace_width, dtype=torch.float32)
            center = self.kspace_width // 2
            start = center - self.initial_num_lines // 2
            end = start + self.initial_num_lines
            mask[:, start:end] = 1
        else:
            # Radial: acquire evenly distributed spokes
            mask = torch.zeros(batch_size, self.num_spokes, dtype=torch.float32)
            # Select evenly spaced spokes (e.g., 8 spokes -> 0, 25, 50, 75, 100, 125, 150, 175)
            step = self.num_spokes // self.initial_num_lines
            for i in range(self.initial_num_lines):
                spoke_idx = (i * step) % self.num_spokes
                mask[:, spoke_idx] = 1

        return mask

    def _reconstruct_from_mask(
        self,
        kspace_list: List[np.ndarray],
        mask: torch.Tensor,
    ) -> np.ndarray:
        """
        Reconstruct images from masked k-space.

        For Cartesian: Uses zero-filling with IFFT.
        For Radial: Uses NUFFT adjoint with density compensation.

        Args:
            kspace_list: List of k-space arrays
                - Cartesian: (readout, phase_encode, 2)
                - Radial: (n_spokes, n_samples, 2)
            mask: Acquisition mask (batch, num_actions)
                - Cartesian: num_actions = num_phase_encode_lines
                - Radial: num_actions = num_spokes

        Returns:
            Reconstructed images (batch, H, W, 2)
        """
        if self._use_ma_varnet:
            return self._reconstruct_ma_varnet(kspace_list, mask)
        elif self.data_type == 'cartesian':
            return self._reconstruct_cartesian(kspace_list, mask)
        else:
            return self._reconstruct_radial(kspace_list, mask)

    def _reconstruct_cartesian(
        self,
        kspace_list: List[np.ndarray],
        mask: torch.Tensor,
    ) -> np.ndarray:
        """
        Reconstruct images from Cartesian k-space using zero-filling IFFT.

        Args:
            kspace_list: List of k-space arrays (readout, phase_encode, 2)
            mask: Acquisition mask (batch, num_phase_encode)

        Returns:
            Reconstructed images (batch, readout, phase_encode, 2)
        """
        batch_size = len(kspace_list)

        # Stack k-space data and convert to torch complex tensor
        kspace_np = np.stack(kspace_list)  # (batch, H, W, 2)
        kspace_complex = torch.complex(
            torch.from_numpy(kspace_np[..., 0]),
            torch.from_numpy(kspace_np[..., 1])
        )  # (batch, H, W)

        # Apply mask along phase-encoding dimension (broadcast)
        mask_2d = mask.unsqueeze(1)  # (batch, 1, W)
        masked_kspace = kspace_complex * mask_2d  # (batch, H, W)

        # IFFT reconstruction using PyTorch
        kspace_shifted = torch.fft.ifftshift(masked_kspace, dim=(-2, -1))
        image = torch.fft.ifft2(kspace_shifted)
        image = torch.fft.fftshift(image, dim=(-2, -1))

        # Convert to real/imag channels: (batch, H, W, 2)
        recon = torch.stack([image.real, image.imag], dim=-1)

        return recon.numpy().astype(np.float32)

    def _reconstruct_radial(
        self,
        kspace_list: List[np.ndarray],
        mask: torch.Tensor,
    ) -> np.ndarray:
        """
        Reconstruct images from radial k-space using NUFFT adjoint.

        Uses GPU-accelerated cufinufft when available, falls back to CPU finufft.

        Args:
            kspace_list: List of radial k-space arrays (n_spokes, n_samples, 2)
            mask: Spoke acquisition mask (batch, n_spokes)

        Returns:
            Reconstructed images (batch, 400, 200, 2) - directly matches Cartesian
        """
        batch_size = len(kspace_list)
        n_spokes = self.num_spokes
        n_samples = self.num_samples

        # NUFFT output dimensions - directly (400, 200) to match Cartesian
        nufft_height = 400
        nufft_width = 200

        # Get target for energy normalization (same normalization as k-space)
        gt = self._current_ground_truth.numpy() if self._current_ground_truth is not None else None

        # Determine device for GPU NUFFT
        use_gpu = CUFINUFFT_AVAILABLE and torch.cuda.is_available()
        device = torch.device('cuda') if use_gpu else torch.device('cpu')

        recon_list = []

        for i in range(batch_size):
            # Get k-space for this sample: (n_spokes, n_samples, 2) -> complex
            kspace_real = kspace_list[i]
            kspace_complex = kspace_real[..., 0] + 1j * kspace_real[..., 1]  # (n_spokes, n_samples)

            # Get mask for this sample
            spoke_mask = mask[i].numpy()  # (n_spokes,)

            # Select acquired spokes
            acquired_indices = np.where(spoke_mask > 0.5)[0]

            if len(acquired_indices) == 0:
                # No spokes acquired, return zeros
                recon = np.zeros((nufft_height, nufft_width), dtype=np.complex64)
            else:
                # Get acquired k-space samples and corresponding trajectory
                acquired_kspace = kspace_complex[acquired_indices, :]  # (n_acquired, n_samples)
                acquired_trajectory = self._trajectory[acquired_indices, :, :]  # (n_acquired, n_samples, 2)

                # Flatten for NUFFT
                kspace_flat = acquired_kspace.flatten().astype(np.complex64)  # (n_acquired * n_samples,)
                trajectory_flat = acquired_trajectory.reshape(-1, 2).astype(np.float32)  # (n_acquired * n_samples, 2)

                if use_gpu:
                    # GPU-accelerated cufinufft (direct usage for speed)
                    # Convert trajectory from [-0.5, 0.5] to [-pi, pi]
                    traj_x = torch.from_numpy(trajectory_flat[:, 0] * 2 * np.pi).to(device)
                    traj_y = torch.from_numpy(trajectory_flat[:, 1] * 2 * np.pi).to(device)
                    kspace_gpu = torch.from_numpy(kspace_flat).to(device)

                    # Compute simple density compensation (inverse of sampling density)
                    # For radial: density ~ |k| (distance from center)
                    k_radius = torch.sqrt(traj_x**2 + traj_y**2)
                    density = k_radius.clamp(min=0.01)  # Avoid division by zero at center
                    kspace_weighted = kspace_gpu * density

                    # Type 1 NUFFT (adjoint): nonuniform -> uniform
                    plan = cufinufft.Plan(1, (nufft_height, nufft_width), eps=1e-6, dtype=np.complex64)
                    plan.setpts(traj_x, traj_y)
                    recon_gpu = plan.execute(kspace_weighted)
                    recon = recon_gpu.cpu().numpy()
                else:
                    # CPU finufft via mrinufft
                    nufft_op = get_operator(
                        "finufft",
                        samples=trajectory_flat,
                        shape=(nufft_height, nufft_width),
                        density="cell_count",
                        n_coils=1,
                        eps=1e-6
                    )
                    recon = nufft_op.adj_op(kspace_flat)

                # Energy normalization to match target (same as batch_transform)
                if gt is not None:
                    target_i = gt[i]  # (400, 200, 2)
                    target_complex = target_i[..., 0] + 1j * target_i[..., 1]  # (400, 200)
                    target_energy = np.sum(np.abs(target_complex)**2)
                    recon_energy = np.sum(np.abs(recon)**2)
                    if recon_energy > 0:
                        scale = np.sqrt(target_energy / recon_energy)
                        recon = recon * scale

            # Convert to real/imag: (400, 200, 2) - no transpose needed
            recon_real = np.stack([recon.real, recon.imag], axis=-1).astype(np.float32)
            recon_list.append(recon_real)

        return np.stack(recon_list)  # (batch, 400, 200, 2)

    def _compute_score(
        self,
        reconstruction: np.ndarray,
        ground_truth: torch.Tensor,
        implant_masks: Optional[List[np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Compute reconstruction quality metrics.

        Args:
            reconstruction: Reconstructed images (batch, H, W, 2)
            ground_truth: Ground truth images (batch, H, W, 2)
            implant_masks: Optional list of implant masks (H, W) where 1=implant region to exclude

        Returns:
            Dictionary of metric scores for each batch element
        """
        # Apply MAR network if available (for metal/mar modes)
        # Skip if MA-VarNet is used (it handles MAR internally)
        if self._use_mar_network and not self._use_ma_varnet:
            reconstruction = self._apply_mar_network(reconstruction)

        gt = ground_truth.cpu().numpy()

        # Compute magnitude images
        recon_mag = np.sqrt(reconstruction[..., 0]**2 + reconstruction[..., 1]**2)
        gt_mag = np.sqrt(gt[..., 0]**2 + gt[..., 1]**2)

        batch_size = recon_mag.shape[0]
        scores = {
            'mse': np.zeros(batch_size),
            'nmse': np.zeros(batch_size),
            'mae': np.zeros(batch_size),
            'ssim': np.zeros(batch_size),
            'psnr': np.zeros(batch_size),
        }

        for i in range(batch_size):
            pred = recon_mag[i]
            target = gt_mag[i]

            # Get implant mask for this sample (if using masked loss)
            mask = None
            if implant_masks is not None and i < len(implant_masks):
                mask = implant_masks[i]
                if mask is not None and np.sum(mask) > 0:
                    # Create valid region mask (1 = valid, 0 = implant to exclude)
                    valid_mask = (mask == 0).astype(np.float32)
                else:
                    mask = None  # No implant in this slice

            # Optionally normalize for comparison
            if self.normalize_score:
                # Normalize by target max (same as train_ma_varnet)
                target_max = target.max()
                pred_norm = pred / (target_max + 1e-8)
                target_norm = target / (target_max + 1e-8)
            else:
                # Use raw values
                pred_norm = pred
                target_norm = target

            if mask is not None and self.use_masked_loss:
                # Masked metrics: exclude implant region
                valid_mask = (mask == 0).astype(np.float32)

                # For MSE/NMSE: compute only on valid pixels
                diff_sq = (pred_norm - target_norm) ** 2
                num_valid = np.sum(valid_mask)

                if num_valid > 0:
                    scores['mse'][i] = np.sum(diff_sq * valid_mask) / num_valid
                    scores['nmse'][i] = np.sum(diff_sq * valid_mask) / (np.sum((target_norm ** 2) * valid_mask) + 1e-8)
                    scores['mae'][i] = np.sum(np.abs(pred_norm - target_norm) * valid_mask) / num_valid
                else:
                    scores['mse'][i] = np.mean(diff_sq)
                    scores['nmse'][i] = np.sum(diff_sq) / (np.sum(target_norm ** 2) + 1e-8)
                    scores['mae'][i] = np.mean(np.abs(pred_norm - target_norm))

                # For SSIM: set implant region to same value in both images
                # This makes SSIM = 1 in implant region, so it doesn't affect the score
                pred_masked = pred_norm.copy()
                target_masked = target_norm.copy()
                implant_region = (mask == 1)
                pred_masked[implant_region] = target_masked[implant_region]

                # data_range depends on normalization setting
                if self.normalize_score:
                    data_range = 1.0
                else:
                    data_range = target_masked.max()
                scores['ssim'][i] = ssim_metric(target_masked, pred_masked, data_range=data_range)

                # For PSNR: compute on valid region only
                if num_valid > 0:
                    mse_valid = np.sum(diff_sq * valid_mask) / num_valid
                    if mse_valid > 0:
                        scores['psnr'][i] = 10 * np.log10((data_range ** 2) / mse_valid)
                    else:
                        scores['psnr'][i] = 100.0  # Perfect reconstruction
                else:
                    scores['psnr'][i] = psnr_metric(target_norm, pred_norm, data_range=data_range)
            else:
                # Standard metrics (no masking)
                # MSE
                scores['mse'][i] = np.mean((pred_norm - target_norm) ** 2)

                # NMSE
                scores['nmse'][i] = np.sum((pred_norm - target_norm) ** 2) / (np.sum(target_norm ** 2) + 1e-8)

                # MAE
                scores['mae'][i] = np.mean(np.abs(pred_norm - target_norm))

                # data_range depends on normalization setting
                if self.normalize_score:
                    data_range = 1.0
                else:
                    data_range = target_norm.max()

                # SSIM
                scores['ssim'][i] = ssim_metric(target_norm, pred_norm, data_range=data_range)

                # PSNR
                scores['psnr'][i] = psnr_metric(target_norm, pred_norm, data_range=data_range)

        return scores

    def reset(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Start a new acquisition episode."""
        self._did_reset = True
        self._steps_since_reset = 0
        self._sampling_history = []

        try:
            kspace, _, ground_truth, attrs, fname, slice_id = next(self._current_data_handler)
        except StopIteration:
            return {}, {}

        self._current_k_space = kspace
        self._current_ground_truth = torch.from_numpy(np.stack(ground_truth))

        # Extract implant masks from attrs (if loaded)
        self._current_implant_masks = []
        if self._load_implant_mask:
            for attr in attrs:
                implant_mask = attr.get('implant_mask', None)
                self._current_implant_masks.append(implant_mask)
        else:
            self._current_implant_masks = [None] * len(kspace)

        # Create initial mask
        batch_size = len(kspace)
        self._current_mask = self._create_initial_mask(batch_size)

        # Record initial acquired lines/spokes
        if self.data_type == 'cartesian':
            initial_lines = list(range(
                self.kspace_width // 2 - self.initial_num_lines // 2,
                self.kspace_width // 2 + self.initial_num_lines // 2
            ))
        else:  # radial - evenly distributed spokes
            step = self.num_spokes // self.initial_num_lines
            initial_lines = [(i * step) % self.num_spokes for i in range(self.initial_num_lines)]
        self._sampling_history.append(initial_lines)

        # Reconstruct
        self._current_reconstruction = self._reconstruct_from_mask(kspace, self._current_mask)

        # Compute score (with implant masks if using masked loss)
        self._current_score = self._compute_score(
            self._current_reconstruction,
            self._current_ground_truth,
            self._current_implant_masks if self.use_masked_loss else None
        )

        obs = {
            'reconstruction': torch.from_numpy(self._current_reconstruction),
            'mask': self._current_mask.clone(),
            'extra_outputs': {},
        }

        meta = {
            'fname': fname,
            'slice_id': slice_id,
            'current_score': self._current_score,
            'mode': self.mode,
            'has_implant': [m is not None and np.sum(m) > 0 for m in self._current_implant_masks],
        }

        return obs, meta

    def step(
        self, action: Union[int, Sequence[int]]
    ) -> Tuple[Dict[str, Any], np.ndarray, List[bool], Dict]:
        """Perform acquisition step."""
        if not self._did_reset:
            raise RuntimeError("Must call reset() before step()")

        if isinstance(action, int):
            action = [action] * self.num_parallel_episodes

        # Record sampling action
        self._sampling_history.append(list(action))

        # Update mask
        for i, act in enumerate(action):
            self._current_mask[i, act] = 1

        # Reconstruct
        self._current_reconstruction = self._reconstruct_from_mask(
            self._current_k_space, self._current_mask
        )

        # Compute new score (with implant masks if using masked loss)
        new_score = self._compute_score(
            self._current_reconstruction,
            self._current_ground_truth,
            self._current_implant_masks if self.use_masked_loss else None
        )

        # Compute reward (scaled for better learning signal)
        if self.reward_metric == 'combined_ssim_nmse':
            # Combined reward: SSIM improvement (higher=better) + NMSE reduction (lower=better)
            # Both scaled to contribute ~2.5-4 per episode each, total ~5-8 per episode
            ssim_improvement = new_score['ssim'] - self._current_score['ssim']
            nmse_improvement = self._current_score['nmse'] - new_score['nmse']  # Positive when NMSE decreases
            # Use equal weights (both contribute similarly to total reward)
            reward = ssim_improvement * 25.0 + nmse_improvement * 25.0
        else:
            reward = new_score[self.reward_metric] - self._current_score[self.reward_metric]
            if self.reward_metric in ['mse', 'nmse']:
                reward *= -1
        reward *= self.reward_scale  # Scale up for meaningful gradient signal

        self._current_score = new_score
        self._steps_since_reset += 1

        # Check if done
        done = self._check_done()

        obs = {
            'reconstruction': torch.from_numpy(self._current_reconstruction),
            'mask': self._current_mask.clone(),
            'extra_outputs': {},
        }

        return obs, reward, done, {'current_score': self._current_score}

    def try_action(
        self, action: Union[int, Sequence[int]]
    ) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        """Simulate action without changing environment state."""
        if not self._did_reset:
            raise RuntimeError("Must call reset() before try_action()")

        if isinstance(action, int):
            action = [action] * self.num_parallel_episodes

        # Create temporary mask
        temp_mask = self._current_mask.clone()
        for i, act in enumerate(action):
            temp_mask[i, act] = 1

        # Reconstruct
        reconstruction = self._reconstruct_from_mask(self._current_k_space, temp_mask)

        # Compute score (with implant masks if using masked loss)
        score = self._compute_score(
            reconstruction,
            self._current_ground_truth,
            self._current_implant_masks if self.use_masked_loss else None
        )

        obs = {
            'reconstruction': torch.from_numpy(reconstruction),
            'mask': temp_mask,
            'extra_outputs': {},
        }

        return obs, score

    def _check_done(self) -> List[bool]:
        """Check if episodes are complete."""
        # Use phase_encode_size (action space size) - 200 for both Cartesian and radial
        all_acquired = self._current_mask.sum(dim=1) >= self.phase_encode_size
        done = all_acquired.tolist()

        if self.budget and self._steps_since_reset >= self.budget:
            done = [True] * len(done)

        return done

    def get_sampling_history(self) -> List[List[int]]:
        """Return the history of sampled k-space lines for analysis."""
        return self._sampling_history

    def get_current_mask(self) -> np.ndarray:
        """Return current acquisition mask as numpy array."""
        return self._current_mask.cpu().numpy()

    def seed(self, seed: Optional[int] = None):
        """Set random seed."""
        self._seed = seed
        self._rng = np.random.RandomState(seed)
        self._train_data_handler.seed(seed)
        self._val_data_handler.seed(seed)
        self._test_data_handler.seed(seed)

    def set_training(self, reset: bool = False):
        """Set environment to use training data."""
        if reset:
            self._train_data_handler.reset()
        self._current_data_handler = self._train_data_handler
        self._did_reset = False

    def set_val(self, reset: bool = True):
        """Set environment to use validation data."""
        if reset:
            self._val_data_handler.reset()
        self._current_data_handler = self._val_data_handler
        self._did_reset = False

    def set_test(self, reset: bool = True):
        """Set environment to use test data."""
        if reset:
            self._test_data_handler.reset()
        self._current_data_handler = self._test_data_handler
        self._did_reset = False

    @staticmethod
    def score_keys() -> List[str]:
        """Return list of score metric names."""
        return ['mse', 'nmse', 'mae', 'ssim', 'psnr']

    def get_num_train_samples(self) -> int:
        """Return number of training samples."""
        return len(self._train_data_handler)

    def get_num_val_samples(self) -> int:
        """Return number of validation samples."""
        return len(self._val_data_handler)

    def get_num_test_samples(self) -> int:
        """Return number of test samples."""
        return len(self._test_data_handler)

    def get_mar_network(self) -> Optional[torch.nn.Module]:
        """
        Get the MAR network for external optimization (end-to-end training).

        Returns:
            MAR network module if loaded, None otherwise
        """
        return self._mar_network

    def is_mar_trainable(self) -> bool:
        """Check if MAR network is in trainable mode."""
        return self._trainable_mar and self._mar_network is not None

    def get_current_dataset_indices(self) -> List[int]:
        """Get the dataset indices for the most recently loaded batch."""
        return self._current_data_handler.get_current_dataset_indices()

    def load_by_dataset_index(
        self,
        dataset_idx: int,
        split: str = 'test',
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Load a specific slice by dataset index (fast, O(1) access).

        Args:
            dataset_idx: Index into the dataset
            split: Which split to load from ('train', 'val', 'test')

        Returns:
            Tuple of (obs, meta) same as reset()
        """
        # Get the appropriate dataset
        if split == 'train':
            dataset = self._train_data_handler._data_loader.dataset
        elif split == 'val':
            dataset = self._val_data_handler._data_loader.dataset
        elif split == 'test':
            dataset = self._test_data_handler._data_loader.dataset
        else:
            raise ValueError(f"Invalid split: {split}")

        if dataset_idx < 0 or dataset_idx >= len(dataset):
            raise ValueError(f"Invalid dataset index: {dataset_idx}, dataset size: {len(dataset)}")

        # Load the specific sample directly by index
        kspace, _, ground_truth, attrs, fname, slice_id = dataset[dataset_idx]

        # Set up environment state (similar to reset())
        self._did_reset = True
        self._steps_since_reset = 0
        self._sampling_history = []

        # Wrap in lists for batch dimension
        self._current_k_space = [kspace]
        self._current_ground_truth = torch.from_numpy(np.stack([ground_truth]))

        # Extract implant mask
        self._current_implant_masks = []
        if self._load_implant_mask:
            implant_mask = attrs.get('implant_mask', None)
            self._current_implant_masks.append(implant_mask)
        else:
            self._current_implant_masks = [None]

        # Create initial mask
        self._current_mask = self._create_initial_mask(1)

        # Record initial acquired lines/spokes
        if self.data_type == 'cartesian':
            initial_lines = list(range(
                self.kspace_width // 2 - self.initial_num_lines // 2,
                self.kspace_width // 2 + self.initial_num_lines // 2
            ))
        else:  # radial - evenly distributed spokes
            step = self.num_spokes // self.initial_num_lines
            initial_lines = [(i * step) % self.num_spokes for i in range(self.initial_num_lines)]
        self._sampling_history.append(initial_lines)

        # Reconstruct
        self._current_reconstruction = self._reconstruct_from_mask(
            self._current_k_space, self._current_mask
        )

        # Compute score
        self._current_score = self._compute_score(
            self._current_reconstruction,
            self._current_ground_truth,
            self._current_implant_masks if self.use_masked_loss else None
        )

        obs = {
            'reconstruction': torch.from_numpy(self._current_reconstruction),
            'mask': self._current_mask.clone(),
            'extra_outputs': {},
        }

        meta = {
            'fname': [fname],
            'slice_id': [slice_id],
            'current_score': self._current_score,
            'mode': self.mode,
            'has_implant': [self._current_implant_masks[0] is not None and
                           np.sum(self._current_implant_masks[0]) > 0],
        }

        return obs, meta


# Test
if __name__ == "__main__":
    csv_path = "dataset_split.csv"

    print("=" * 60)
    print("Testing TSE Environment")
    print("=" * 60)

    # Test clean mode
    print("\n--- Testing 'clean' mode ---")
    env = TSEEnv(
        csv_path=csv_path,
        mode='clean',
        num_parallel_episodes=2,
        budget=34,
        seed=42,
        initial_num_lines=16,
    )

    print(f"Environment configuration:")
    print(f"  Mode: {env.mode}")
    print(f"  K-space shape: {env.kspace_height} x {env.kspace_width}")
    print(f"  Readout (fully sampled): {env.readout_size}")
    print(f"  Phase encode (action space): {env.phase_encode_size}")
    print(f"  Budget: {env.budget}")
    print(f"  Initial lines: {env.initial_num_lines}")

    # Test reset and step
    obs, meta = env.reset()
    if obs:
        print(f"\nReset successful:")
        print(f"  Reconstruction shape: {obs['reconstruction'].shape}")
        print(f"  Mask shape: {obs['mask'].shape}")
        print(f"  Mask sum (acquired lines): {obs['mask'].sum(dim=1).tolist()}")
        print(f"  Initial SSIM: {meta['current_score']['ssim']}")

        # Test a few steps
        for step in range(3):
            action = [50 + step * 10, 150 - step * 10]
            obs, reward, done, info = env.step(action)
            print(f"\nStep {step + 1}:")
            print(f"  Action: {action}")
            print(f"  Reward: {reward}")
            print(f"  SSIM: {info['current_score']['ssim']}")
            print(f"  Acquired lines: {obs['mask'].sum(dim=1).tolist()}")

        # Show sampling history
        print(f"\nSampling history: {env.get_sampling_history()}")
    else:
        print("No data available!")
