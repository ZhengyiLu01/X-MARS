# Copyright (c) 2024
# TSE Data Loader for Active MRI Acquisition

"""
TSE Data Loader for Active MRI Acquisition
==========================================
Custom data loader for TSE (Turbo Spin Echo) MRI data.

Supports paired clean/metal data for Metal Artifact Reduction (MAR) experiments.

Data types:
    - 'cartesian': Standard Cartesian k-space (default)
    - 'radial': Radial k-space with spoke-based sampling

Cartesian data format (per .mat file):
    - kspace: (readout, phase_encode, slices) = (400, 200, nslices) complex
    - im: (readout, phase_encode, slices) complex reconstructed image

Radial data format (per .mat file):
    - radial_kspace: (slices, n_spokes, n_samples) = (40, 200, 400) complex
    - im: (slices, height, width) = (40, 200, 400) complex reconstructed image
    - trajectory: (n_spokes, n_samples, 2) radial trajectory coordinates

Experiment modes:
    - 'clean': Train/test on clean data only (baseline)
    - 'metal': Train/test on metal data only
    - 'mar': Metal Artifact Reduction - metal input, clean target (paired)

Split strategy:
    - Subject-level split based on dataset_split.csv
    - Remove first 2 and last 2 slices per subject
"""

import os
import warnings
from typing import Callable, List, Optional, Tuple, Dict, Any

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.utils.data
from scipy.ndimage import zoom

# Suppress mrinufft coordinate rescaling warnings (harmless, just informational)
warnings.filterwarnings('ignore', module='mrinufft._utils')

# Optional NUFFT imports for radial reconstruction
try:
    from mrinufft import get_operator
    NUFFT_AVAILABLE = True
except ImportError:
    NUFFT_AVAILABLE = False

# GPU-accelerated NUFFT (cufinufft) - much faster than CPU finufft
try:
    import cufinufft
    CUFINUFFT_AVAILABLE = True
except ImportError:
    CUFINUFFT_AVAILABLE = False

# torchkbnufft — used for target reconstruction to match model's NUFFT pipeline
try:
    import torchkbnufft as tkbn
    TKBN_AVAILABLE = True
except ImportError:
    TKBN_AVAILABLE = False


# Pre-computed k-space normalization factors from training set
# K-space is derived from im field via FFT (default norm): kspace = fft2(im)
# These constants ensure consistent normalization across train/val/test splits
KSPACE_NORM_FACTOR_CLEAN = 6.368638671875000e+03  # mean(|fft2(im)|) for clean mode
KSPACE_NORM_FACTOR_METAL = 6.992126464843750e+03  # mean(|fft2(im)|) for metal/mar mode


class TSEDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for TSE (Turbo Spin Echo) MRI data.

    Supports three modes:
        - 'clean': kspace from clean, target from clean
        - 'metal': kspace from metal, target from metal
        - 'mar': kspace from metal, target from clean (Metal Artifact Reduction)

    Args:
        csv_path: Path to dataset_split.csv
        split: One of 'train', 'val', 'test'
        mode: One of 'clean', 'metal', 'mar'
        transform: Optional transform function
        num_edge_slices: Number of edge slices to remove from each end (default: 2)
        normalize: Whether to normalize k-space and images (default: True)
    """

    VALID_MODES = ['clean', 'metal', 'mar']

    # Phantom resolution: 800x400x240 at 0.5mm/0.5mm/3mm
    # Output resolution: 400x200x40 at 1mm/1mm/3mm (resampled)
    PHANTOM_SHAPE = (800, 400, 240)
    OUTPUT_SHAPE = (400, 200, 40)

    # Normalization constant for dfmap (maps observed range to roughly [-1, 1])
    DFMAP_NORM_FACTOR = 30000.0  # Hz

    def __init__(
        self,
        csv_path: str,
        split: str,
        mode: str = 'clean',
        transform: Optional[Callable] = None,
        num_edge_slices: int = 2,
        normalize: bool = True,
        load_implant_mask: bool = False,
        load_dfmap: bool = False,
    ):
        assert split in ['train', 'val', 'test'], f"Invalid split: {split}"
        assert mode in self.VALID_MODES, f"Invalid mode: {mode}. Must be one of {self.VALID_MODES}"

        self.csv_path = csv_path
        self.split = split
        self.mode = mode
        self.transform = transform
        self.num_edge_slices = num_edge_slices
        self.normalize = normalize
        self.load_implant_mask = load_implant_mask
        self.load_dfmap = load_dfmap

        # Load CSV and filter by split
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df['split'] == split].reset_index(drop=True)

        # Build example list
        # For 'clean' mode: (clean_path, slice_idx, subject_name, mask_source_path)
        # For 'metal'/'mar' mode: (clean_path, metal_path, slice_idx, subject_name, mask_source_path)
        self.examples: List[Tuple] = []
        self._kspace_shape = None

        # Use pre-computed normalization factor based on mode
        # clean mode uses clean k-space, metal/mar modes use metal k-space
        if self.mode == 'clean':
            self._normalization_factor = KSPACE_NORM_FACTOR_CLEAN
        else:  # 'metal' or 'mar'
            self._normalization_factor = KSPACE_NORM_FACTOR_METAL

        # Detect mask loading strategy from CSV columns:
        #   'metal_mask_path' column → load implant_mask directly from HDF5 file (external dataset)
        #   'metal_phantom_path' column → resample from phantom file
        self._mask_from_metal = 'metal_mask_path' in self.df.columns

        # Cache for resampled implant masks (subject_name -> mask)
        self._implant_mask_cache: Dict[str, np.ndarray] = {}
        # Cache for resampled and normalized dfmaps (subject_name -> dfmap)
        self._dfmap_cache: Dict[str, np.ndarray] = {}

        self._build_examples()

    def _build_examples(self):
        """Build list of examples based on mode."""
        print(f"Building {self.split} dataset (mode={self.mode}, load_mask={self.load_implant_mask})...")

        skipped_missing = 0
        skipped_slices = 0

        for idx, row in self.df.iterrows():
            clean_path = row['clean_result_path']
            metal_path = row.get('metal_result_path', '')
            subject_name = row['subject_name']

            # Get mask source path (column depends on dataset type)
            if self._mask_from_metal:
                mask_source_path = row.get('metal_mask_path', '')
            else:
                mask_source_path = row.get('metal_phantom_path', '')

            # Check file existence based on mode
            if not os.path.exists(clean_path):
                skipped_missing += 1
                continue

            if self.mode in ['metal', 'mar']:
                if pd.isna(metal_path) or metal_path == '' or not os.path.exists(metal_path):
                    skipped_missing += 1
                    continue

            # Check mask source path if loading masks
            if self.load_implant_mask and self.mode in ['metal', 'mar']:
                if pd.isna(mask_source_path) or mask_source_path == '' or not os.path.exists(mask_source_path):
                    print(f"Warning: Missing mask source for {subject_name}, mask will be zeros")
                    mask_source_path = ''

            try:
                num_slices = self._get_num_slices(clean_path)

                # Skip edge slices
                valid_slice_start = self.num_edge_slices
                valid_slice_end = num_slices - self.num_edge_slices

                if valid_slice_end <= valid_slice_start:
                    skipped_slices += 1
                    continue

                for slice_idx in range(valid_slice_start, valid_slice_end):
                    if self.mode == 'clean':
                        self.examples.append((clean_path, slice_idx, subject_name, ''))
                    else:  # 'metal' or 'mar'
                        self.examples.append((clean_path, metal_path, slice_idx, subject_name, mask_source_path))

            except Exception as e:
                print(f"Error processing {clean_path}: {e}")
                continue

        print(f"Built {self.split} dataset: {len(self.examples)} slices from {len(self.df)} subjects")
        if skipped_missing > 0:
            print(f"  Skipped {skipped_missing} subjects (missing files)")
        if skipped_slices > 0:
            print(f"  Skipped {skipped_slices} subjects (insufficient slices)")

    def _get_num_slices(self, mat_path: str) -> int:
        """
        Get number of slices from a .mat file.

        Data in file is stored as (slices, phase_encode, readout), so slices is dim 0.
        """
        with h5py.File(mat_path, 'r') as f:
            if 'im' in f:
                return f['im'].shape[0]  # (slices, phase, readout)

        raise ValueError(f"Could not determine number of slices in {mat_path}")

    def _load_mat_file(self, mat_path: str) -> Dict[str, np.ndarray]:
        """
        Load image data from .mat file (handles HDF5 format).

        Data format in file:
            - im: (slices, phase_encode, readout) = (40, 200, 400) with complex dtype

        Returns data transposed to (readout, phase_encode, slices) = (400, 200, 40)
        K-space is derived from im via FFT, not loaded from file.
        """
        with h5py.File(mat_path, 'r') as f:
            data = {}

            # Load im: (slices, phase, readout) -> (readout, phase, slices)
            if 'im' in f:
                arr = f['im'][:]
                if arr.dtype.names and 'real' in arr.dtype.names:
                    complex_arr = arr['real'] + 1j * arr['imag']
                else:
                    complex_arr = arr
                data['im'] = np.transpose(complex_arr, (2, 1, 0))

            return data

    def _load_implant_mask(self, phantom_path: str, subject_name: str) -> np.ndarray:
        """
        Load and resample implant mask from phantom file.

        The phantom mask is at 800x400x240 (0.5mm resolution) and needs to be
        resampled to 400x200x40 (1mm resolution) to match the output data.

        Args:
            phantom_path: Path to metal phantom .mat file
            subject_name: Subject identifier for caching

        Returns:
            Binary mask of shape (400, 200, 40) where 1 = implant region
        """
        # Check cache first
        if subject_name in self._implant_mask_cache:
            return self._implant_mask_cache[subject_name]

        if not phantom_path or not os.path.exists(phantom_path):
            # Return zeros if no phantom available
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._implant_mask_cache[subject_name] = mask
            return mask

        try:
            # Load phantom file (scipy.io for non-HDF5 .mat)
            data = sio.loadmat(phantom_path)
            phantom = data['phantom'][0, 0]
            phantom_mask = phantom['mask']  # (800, 400, 240)

            # Create binary implant mask (mask == 0 is implant region)
            implant_mask = (phantom_mask == 0).astype(np.float32)

            # Resample from 800x400x240 to 400x200x40
            # Spatial: 0.5mm -> 1mm (factor 0.5)
            # Slices: 240 -> 40 (factor 1/6, but we select every 6th slice)
            zoom_factors = (
                self.OUTPUT_SHAPE[0] / self.PHANTOM_SHAPE[0],  # 400/800 = 0.5
                self.OUTPUT_SHAPE[1] / self.PHANTOM_SHAPE[1],  # 200/400 = 0.5
                self.OUTPUT_SHAPE[2] / self.PHANTOM_SHAPE[2],  # 40/240 = 0.167
            )

            # Use order=0 (nearest neighbor) to preserve binary nature
            resampled_mask = zoom(implant_mask, zoom_factors, order=0)

            # Ensure binary and correct shape
            resampled_mask = (resampled_mask > 0.5).astype(np.float32)

            # Cache for future use
            self._implant_mask_cache[subject_name] = resampled_mask

            return resampled_mask

        except Exception as e:
            print(f"Error loading implant mask from {phantom_path}: {e}")
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._implant_mask_cache[subject_name] = mask
            return mask

    def _load_implant_mask_from_metal(self, metal_path: str, subject_name: str) -> np.ndarray:
        """
        Load implant mask directly from metal HDF5 file (external dataset data).

        The mask is stored as 'implant_mask' field at (slices, 200, 400) uint8.
        Transposed to (400, 200, slices) to match data orientation.

        Args:
            metal_path: Path to metal .mat file containing 'implant_mask'
            subject_name: Subject identifier for caching

        Returns:
            Binary mask of shape (400, 200, slices) where 1 = implant region
        """
        if subject_name in self._implant_mask_cache:
            return self._implant_mask_cache[subject_name]

        if not metal_path or not os.path.exists(metal_path):
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._implant_mask_cache[subject_name] = mask
            return mask

        try:
            with h5py.File(metal_path, 'r') as f:
                if 'implant_mask' in f:
                    # Shape: (slices, 200, 400) -> transpose to (400, 200, slices)
                    raw = f['implant_mask'][:].astype(np.float32)
                    mask = np.transpose(raw, (2, 1, 0))
                else:
                    print(f"Warning: 'implant_mask' not found in {metal_path}, using zeros")
                    mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
        except Exception as e:
            print(f"Error loading implant mask from {metal_path}: {e}")
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)

        self._implant_mask_cache[subject_name] = mask
        return mask

    def _load_implant_mask_slice(
        self, mask_source_path: str, subject_name: str, slice_idx: int
    ) -> np.ndarray:
        """
        Load implant mask for a single slice.

        Loading strategy is determined by CSV column (set in __init__):
            - metal_mask_path column → load 'implant_mask' directly from HDF5 (external dataset)
            - metal_phantom_path column → resample from phantom file
        Args:
            mask_source_path: Path to metal file or phantom file (depends on CSV column)
            subject_name: Subject identifier for caching
            slice_idx: Slice index

        Returns:
            Binary mask (400, 200) where 1 = implant region
        """
        if self._mask_from_metal:
            full_mask = self._load_implant_mask_from_metal(mask_source_path, subject_name)
        else:
            full_mask = self._load_implant_mask(mask_source_path, subject_name)
        return full_mask[:, :, slice_idx]  # (400, 200)

    def _load_dfmap(self, phantom_path: str, subject_name: str) -> np.ndarray:
        """
        Load and resample B0 field map (dfmap) from phantom file.

        The phantom dfmap is at 800x400x240 and needs to be resampled
        to 400x200x40 to match the output data. Normalized by DFMAP_NORM_FACTOR.

        Args:
            phantom_path: Path to metal phantom .mat file
            subject_name: Subject identifier for caching

        Returns:
            Normalized dfmap of shape (400, 200, 40), roughly in [-1, 1]
        """
        if subject_name in self._dfmap_cache:
            return self._dfmap_cache[subject_name]

        if not phantom_path or not os.path.exists(phantom_path):
            dfmap = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._dfmap_cache[subject_name] = dfmap
            return dfmap

        try:
            data = sio.loadmat(phantom_path)
            phantom = data['phantom'][0, 0]
            dfmap_raw = phantom['dfmap']  # (800, 400, 240) float32, in Hz

            zoom_factors = (
                self.OUTPUT_SHAPE[0] / self.PHANTOM_SHAPE[0],
                self.OUTPUT_SHAPE[1] / self.PHANTOM_SHAPE[1],
                self.OUTPUT_SHAPE[2] / self.PHANTOM_SHAPE[2],
            )
            resampled = zoom(dfmap_raw, zoom_factors, order=3)
            normalized = (resampled / self.DFMAP_NORM_FACTOR).astype(np.float32)

            self._dfmap_cache[subject_name] = normalized
            return normalized

        except Exception as e:
            print(f"Error loading dfmap from {phantom_path}: {e}")
            dfmap = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._dfmap_cache[subject_name] = dfmap
            return dfmap

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        """
        Returns:
            kspace: Input k-space (from clean or metal depending on mode)
            mask: Dummy mask placeholder
            target: Target image (from clean or metal depending on mode)
            attrs: Metadata dictionary (includes 'implant_mask' if load_implant_mask=True)
            subject_name: Subject identifier
            slice_idx: Slice index
        """
        if self.mode == 'clean':
            mat_path, slice_idx, subject_name, mask_source_path = self.examples[idx]
            kspace_path = mat_path
            target_path = mat_path
        else:  # 'metal' or 'mar'
            clean_path, metal_path, slice_idx, subject_name, mask_source_path = self.examples[idx]
            # For 'metal': input=metal, target=metal
            # For 'mar': input=metal, target=clean
            kspace_path = metal_path
            target_path = clean_path if self.mode == 'mar' else metal_path

        # Load target image directly from 'im' field (noiseless ground truth)
        target_data = self._load_mat_file(target_path)
        target_slice = target_data['im'][:, :, slice_idx].astype(np.complex64)  # (400, 200)

        # Load input image and compute k-space via FFT (perfect FFT pair with 'im')
        kspace_data = self._load_mat_file(kspace_path)
        im_slice = kspace_data['im'][:, :, slice_idx]  # (400, 200) complex
        kspace_slice = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(im_slice))).astype(np.complex64)

        # Store k-space shape
        if self._kspace_shape is None:
            self._kspace_shape = kspace_slice.shape

        # No fixed-factor normalization — model handles normalization internally
        # via NormUnet-style per-instance norm in each cascade CNN.
        # Compute per-sample max_value for SSIM data_range in loss.
        target_mag = np.sqrt(target_slice.real ** 2 + target_slice.imag ** 2)
        max_value = float(target_mag.max())

        # Convert to real-valued arrays (readout, phase_encode, 2)
        kspace_real = np.stack([kspace_slice.real, kspace_slice.imag], axis=-1).astype(np.float32)
        target_real = np.stack([target_slice.real, target_slice.imag], axis=-1).astype(np.float32)

        # Load implant mask if requested (for MAR mode)
        implant_mask_slice = None
        if self.load_implant_mask and self.mode in ['metal', 'mar']:
            implant_mask_slice = self._load_implant_mask_slice(
                mask_source_path, subject_name, slice_idx)

        # Load dfmap if requested (for B0 estimation training)
        dfmap_slice = None
        if self.load_dfmap and self.mode in ['metal', 'mar']:
            full_dfmap = self._load_dfmap(mask_source_path, subject_name)
            dfmap_slice = full_dfmap[:, :, slice_idx]  # (400, 200)

        # Attributes
        attrs = {
            'subject_name': subject_name,
            'kspace_path': kspace_path,
            'target_path': target_path,
            'slice_idx': slice_idx,
            'mode': self.mode,
            'max_value': max_value,
            'implant_mask': implant_mask_slice,  # None if not loading or clean mode
            'dfmap': dfmap_slice,  # None if not loading or clean mode
        }

        if self.transform is not None:
            return self.transform(
                kspace_real,
                torch.zeros(kspace_real.shape[1]),
                target_real,
                attrs,
                subject_name,
                slice_idx,
            )

        return (
            kspace_real,
            torch.zeros(kspace_real.shape[1]),
            target_real,
            attrs,
            subject_name,
            slice_idx,
        )

    @property
    def kspace_shape(self) -> Tuple[int, int]:
        """Return k-space dimensions (readout, phase_encode) = (400, 200)."""
        if self._kspace_shape is None and len(self.examples) > 0:
            if self.mode == 'clean':
                mat_path = self.examples[0][0]
            else:
                mat_path = self.examples[0][0]  # clean_path
            data = self._load_mat_file(mat_path)
            self._kspace_shape = data['im'][:, :, 0].shape
        return self._kspace_shape


# Pre-computed normalization factors for radial k-space
RADIAL_KSPACE_NORM_FACTOR_CLEAN = 1.0  # Will be computed on first run
RADIAL_KSPACE_NORM_FACTOR_METAL = 1.0  # Will be computed on first run


class RadialTSEDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for Radial TSE MRI data.

    Supports three modes:
        - 'clean': radial kspace from clean, target from clean
        - 'metal': radial kspace from metal, target from metal
        - 'mar': radial kspace from metal, target from clean (Metal Artifact Reduction)

    Args:
        csv_path: Path to dataset_split_radial.csv (with radial k-space paths)
        split: One of 'train', 'val', 'test'
        mode: One of 'clean', 'metal', 'mar'
        transform: Optional transform function
        num_edge_slices: Number of edge slices to remove from each end (default: 2)
        normalize: Whether to normalize k-space and images (default: True)
    """

    VALID_MODES = ['clean', 'metal', 'mar']

    # Radial k-space dimensions
    # radial_kspace: (n_slices=40, n_spokes=200, n_samples=400)
    # im (raw): (n_slices=40, height=200, width=400)
    # im (after rot90): (400, 200) - matches Cartesian orientation
    NUM_SPOKES = 200
    NUM_SAMPLES = 400
    IMAGE_HEIGHT = 400  # After rotation to match Cartesian
    IMAGE_WIDTH = 200   # After rotation to match Cartesian

    # Phantom resolution: 800x400x240 at 0.5mm/0.5mm/3mm
    # Output resolution: 400x200x40 - same as Cartesian after rotation
    PHANTOM_SHAPE = (800, 400, 240)
    OUTPUT_SHAPE = (400, 200, 40)  # Same as Cartesian

    def __init__(
        self,
        csv_path: str,
        split: str,
        mode: str = 'clean',
        transform: Optional[Callable] = None,
        num_edge_slices: int = 2,
        normalize: bool = True,
        load_implant_mask: bool = False,
        load_dfmap: bool = False,
    ):
        assert split in ['train', 'val', 'test'], f"Invalid split: {split}"
        assert mode in self.VALID_MODES, f"Invalid mode: {mode}. Must be one of {self.VALID_MODES}"

        self.csv_path = csv_path
        self.split = split
        self.mode = mode
        self.transform = transform
        self.num_edge_slices = num_edge_slices
        self.normalize = normalize
        self.load_implant_mask = load_implant_mask
        self.load_dfmap = load_dfmap

        # Load CSV and filter by split
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df['split'] == split].reset_index(drop=True)

        # Build example list
        # (clean_radial_path, metal_radial_path, slice_idx, subject_name)
        self.examples: List[Tuple] = []
        self._kspace_shape = None
        self._trajectory = None  # Shared trajectory for all samples

        # Normalization factor (computed on first access if needed)
        self._normalization_factor = 1.0

        # Detect mask loading strategy from CSV columns:
        #   'metal_mask_path' column → load implant_mask directly from HDF5 file (external dataset)
        #   'metal_phantom_path' column → resample from phantom file
        self._mask_from_metal = 'metal_mask_path' in self.df.columns

        # Cache for resampled implant masks and dfmaps (subject_name -> array)
        self._implant_mask_cache: Dict[str, np.ndarray] = {}
        self._dfmap_cache: Dict[str, np.ndarray] = {}

        self._build_examples()

    def _build_examples(self):
        """Build list of examples based on mode."""
        print(f"Building {self.split} radial dataset (mode={self.mode}, load_mask={self.load_implant_mask})...")

        skipped_missing = 0
        skipped_slices = 0

        for idx, row in self.df.iterrows():
            subject_name = row['subject_name']
            clean_radial_path = row['clean_result_path']
            metal_radial_path = row.get('metal_result_path', '')

            # Get mask source path (column depends on dataset type)
            if self._mask_from_metal:
                mask_source_path = row.get('metal_mask_path', '')
            else:
                mask_source_path = row.get('metal_phantom_path', '')

            # Check file existence based on mode
            if self.mode == 'clean':
                if not os.path.exists(clean_radial_path):
                    skipped_missing += 1
                    continue
            else:  # 'metal' or 'mar'
                if pd.isna(metal_radial_path) or metal_radial_path == '' or not os.path.exists(metal_radial_path):
                    skipped_missing += 1
                    continue
                if self.mode == 'mar' and not os.path.exists(clean_radial_path):
                    skipped_missing += 1
                    continue

            # Check mask source path if loading masks
            if self.load_implant_mask and self.mode in ['metal', 'mar']:
                if pd.isna(mask_source_path) or mask_source_path == '' or not os.path.exists(mask_source_path):
                    print(f"Warning: Missing mask source for {subject_name}, mask will be zeros")
                    mask_source_path = ''

            try:
                num_slices = self._get_num_slices(clean_radial_path if self.mode == 'clean' else metal_radial_path)

                # Skip edge slices
                valid_slice_start = self.num_edge_slices
                valid_slice_end = num_slices - self.num_edge_slices

                if valid_slice_end <= valid_slice_start:
                    skipped_slices += 1
                    continue

                for slice_idx in range(valid_slice_start, valid_slice_end):
                    self.examples.append((clean_radial_path, metal_radial_path, slice_idx, subject_name, mask_source_path))

            except Exception as e:
                print(f"Error processing {subject_name}: {e}")
                continue

        print(f"Built {self.split} radial dataset: {len(self.examples)} slices from {len(self.df)} subjects")
        if skipped_missing > 0:
            print(f"  Skipped {skipped_missing} subjects (missing radial files)")
        if skipped_slices > 0:
            print(f"  Skipped {skipped_slices} subjects (insufficient slices)")

    def _get_num_slices(self, mat_path: str) -> int:
        """Get number of slices from a radial .mat file."""
        with h5py.File(mat_path, 'r') as f:
            if 'radial_kspace' in f:
                return f['radial_kspace'].shape[0]  # (slices, spokes, samples)
            elif 'im' in f:
                return f['im'].shape[0]
        raise ValueError(f"Could not determine number of slices in {mat_path}")

    def _load_radial_mat_file(self, mat_path: str, slice_idx: int) -> Dict[str, np.ndarray]:
        """
        Load radial k-space data from .mat file.

        Radial data format:
            - radial_kspace: (slices, n_spokes, n_samples) with complex dtype
            - im: (slices, height, width) with complex dtype
            - trajectory: (n_spokes, n_samples, 2) radial coordinates

        Returns:
            Dictionary with 'radial_kspace', 'im', and 'trajectory'
        """
        with h5py.File(mat_path, 'r') as f:
            data = {}

            # Load radial k-space for this slice
            if 'radial_kspace' in f:
                arr = f['radial_kspace'][slice_idx]  # (n_spokes, n_samples)
                if arr.dtype.names and 'real' in arr.dtype.names:
                    complex_arr = arr['real'] + 1j * arr['imag']
                else:
                    complex_arr = arr
                data['radial_kspace'] = complex_arr.astype(np.complex64)

            # Load reconstructed image for this slice
            if 'im' in f:
                arr = f['im'][slice_idx]  # (height, width)
                if arr.dtype.names and 'real' in arr.dtype.names:
                    complex_arr = arr['real'] + 1j * arr['imag']
                else:
                    complex_arr = arr
                data['im'] = complex_arr.astype(np.complex64)

            # Load trajectory (same for all slices)
            if 'trajectory' in f and self._trajectory is None:
                self._trajectory = f['trajectory'][:].astype(np.float32)
                data['trajectory'] = self._trajectory
            elif self._trajectory is not None:
                data['trajectory'] = self._trajectory

            return data

    def _reconstruct_from_full_kspace(
        self,
        radial_kspace: np.ndarray,
        trajectory: np.ndarray
    ) -> np.ndarray:
        """
        Reconstruct image from full radial k-space using NUFFT adjoint.

        Uses torchkbnufft with Pipe density compensation — the same pipeline
        as the model's forward pass. This ensures the target and model output
        are at the same scale and use the same PSF, so the network only needs
        to learn the undersampled → fully-sampled mapping.

        Falls back to cufinufft or CPU finufft if torchkbnufft is unavailable.

        Args:
            radial_kspace: Full radial k-space (n_spokes, n_samples) complex
            trajectory: Radial trajectory (n_spokes, n_samples, 2)

        Returns:
            Reconstructed image (400, 200) complex - directly matches Cartesian
        """
        im_size = (self.IMAGE_HEIGHT, self.IMAGE_WIDTH)  # (400, 200)

        # Convert trajectory: (n_spokes, n_samples, 2) in [-0.5, 0.5]
        # → torchkbnufft format: (2, N) in [-pi, pi]
        traj_flat = trajectory.reshape(-1, 2).astype(np.float32)
        traj_scaled = (traj_flat * 2 * np.pi).T.copy()  # (2, N)

        kspace_flat = radial_kspace.flatten().astype(np.complex64)

        if TKBN_AVAILABLE:
            # torchkbnufft + Pipe DCF (matches model's NUFFT pipeline)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            traj_torch = torch.from_numpy(traj_scaled).float().to(device)

            # Cache adjoint NUFFT operator and density compensation
            if not hasattr(self, '_tkbn_adjnufft') or self._tkbn_adjnufft is None:
                self._tkbn_adjnufft = tkbn.KbNufftAdjoint(im_size=im_size).to(device)
                dcomp = tkbn.calc_density_compensation_function(
                    traj_torch, im_size=im_size, num_iterations=10
                )
                if dcomp.is_complex():
                    dcomp = dcomp.real
                self._tkbn_dcomp = dcomp.reshape(1, 1, -1)  # (1, 1, N)

            kspace_tensor = torch.from_numpy(kspace_flat).unsqueeze(0).unsqueeze(0).to(device)
            recon = self._tkbn_adjnufft(
                kspace_tensor * self._tkbn_dcomp, traj_torch
            )
            return recon.squeeze().cpu().numpy().astype(np.complex64)

        # Fallback: cufinufft or CPU finufft
        if not NUFFT_AVAILABLE:
            raise RuntimeError(
                "NUFFT reconstruction requires torchkbnufft or mrinufft. "
                "Install with: pip install torchkbnufft"
            )

        if CUFINUFFT_AVAILABLE and torch.cuda.is_available():
            device = torch.device('cuda')
            traj_x = torch.from_numpy(traj_scaled[0]).to(device)
            traj_y = torch.from_numpy(traj_scaled[1]).to(device)
            kspace_gpu = torch.from_numpy(kspace_flat).to(device)

            k_radius = torch.sqrt(traj_x**2 + traj_y**2)
            density = k_radius.clamp(min=0.01)
            kspace_weighted = kspace_gpu * density

            plan = cufinufft.Plan(1, im_size, eps=1e-6, dtype=np.complex64)
            plan.setpts(traj_x, traj_y)
            recon = plan.execute(kspace_weighted).cpu().numpy()
        else:
            nufft_op = get_operator(
                "finufft", samples=traj_flat,
                shape=im_size, density="cell_count", n_coils=1, eps=1e-6
            )
            recon = nufft_op.adj_op(kspace_flat)

        return recon.astype(np.complex64)

    def _load_implant_mask(self, phantom_path: str, subject_name: str) -> np.ndarray:
        """
        Load and resample implant mask from phantom file.

        The phantom mask is at 800x400x240 (0.5mm resolution) and needs to be
        resampled to 400x200x40 (1mm resolution) to match the output data.
        Same as Cartesian implementation since radial images are rotated to match.

        Args:
            phantom_path: Path to metal phantom .mat file
            subject_name: Subject identifier for caching

        Returns:
            Binary mask of shape (400, 200, 40) where 1 = implant region
        """
        # Check cache first
        if subject_name in self._implant_mask_cache:
            return self._implant_mask_cache[subject_name]

        if not phantom_path or not os.path.exists(phantom_path):
            # Return zeros if no phantom available
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._implant_mask_cache[subject_name] = mask
            return mask

        try:
            # Load phantom file (scipy.io for non-HDF5 .mat)
            data = sio.loadmat(phantom_path)
            phantom = data['phantom'][0, 0]
            phantom_mask = phantom['mask']  # (800, 400, 240)

            # Create binary implant mask (mask == 0 is implant region)
            implant_mask = (phantom_mask == 0).astype(np.float32)

            # Resample from 800x400x240 to 400x200x40 (same as Cartesian)
            zoom_factors = (
                self.OUTPUT_SHAPE[0] / self.PHANTOM_SHAPE[0],  # 400/800 = 0.5
                self.OUTPUT_SHAPE[1] / self.PHANTOM_SHAPE[1],  # 200/400 = 0.5
                self.OUTPUT_SHAPE[2] / self.PHANTOM_SHAPE[2],  # 40/240 = 0.167
            )

            # Use order=0 (nearest neighbor) to preserve binary nature
            resampled_mask = zoom(implant_mask, zoom_factors, order=0)

            # Ensure binary and correct shape
            resampled_mask = (resampled_mask > 0.5).astype(np.float32)

            # Cache for future use
            self._implant_mask_cache[subject_name] = resampled_mask

            return resampled_mask

        except Exception as e:
            print(f"Error loading implant mask from {phantom_path}: {e}")
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._implant_mask_cache[subject_name] = mask
            return mask

    def _load_implant_mask_from_metal(self, metal_path: str, subject_name: str) -> np.ndarray:
        """
        Load implant mask directly from metal HDF5 file (external dataset data).

        The mask is stored as 'implant_mask' field at (slices, 200, 400) uint8.
        Transposed to (400, 200, slices) to match data orientation.

        Args:
            metal_path: Path to metal .mat file containing 'implant_mask'
            subject_name: Subject identifier for caching

        Returns:
            Binary mask of shape (400, 200, slices) where 1 = implant region
        """
        if subject_name in self._implant_mask_cache:
            return self._implant_mask_cache[subject_name]

        if not metal_path or not os.path.exists(metal_path):
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._implant_mask_cache[subject_name] = mask
            return mask

        try:
            with h5py.File(metal_path, 'r') as f:
                if 'implant_mask' in f:
                    # Shape: (slices, 200, 400) -> transpose to (400, 200, slices)
                    raw = f['implant_mask'][:].astype(np.float32)
                    mask = np.transpose(raw, (2, 1, 0))
                else:
                    print(f"Warning: 'implant_mask' not found in {metal_path}, using zeros")
                    mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
        except Exception as e:
            print(f"Error loading implant mask from {metal_path}: {e}")
            mask = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)

        self._implant_mask_cache[subject_name] = mask
        return mask

    def _load_implant_mask_slice(
        self, mask_source_path: str, subject_name: str, slice_idx: int
    ) -> np.ndarray:
        """
        Load implant mask for a single slice.

        Loading strategy is determined by CSV column (set in __init__):
            - metal_mask_path column → load 'implant_mask' directly from HDF5 (external dataset)
            - metal_phantom_path column → resample from phantom file
        Args:
            mask_source_path: Path to metal file or phantom file (depends on CSV column)
            subject_name: Subject identifier for caching
            slice_idx: Slice index

        Returns:
            Binary mask (400, 200) where 1 = implant region
        """
        if self._mask_from_metal:
            full_mask = self._load_implant_mask_from_metal(mask_source_path, subject_name)
        else:
            full_mask = self._load_implant_mask(mask_source_path, subject_name)
        return full_mask[:, :, slice_idx]

    def _load_dfmap(self, phantom_path: str, subject_name: str) -> np.ndarray:
        """Load and resample B0 field map from phantom file. See TSEDataset._load_dfmap."""
        if subject_name in self._dfmap_cache:
            return self._dfmap_cache[subject_name]

        if not phantom_path or not os.path.exists(phantom_path):
            dfmap = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._dfmap_cache[subject_name] = dfmap
            return dfmap

        try:
            data = sio.loadmat(phantom_path)
            phantom = data['phantom'][0, 0]
            dfmap_raw = phantom['dfmap']

            zoom_factors = (
                self.OUTPUT_SHAPE[0] / self.PHANTOM_SHAPE[0],
                self.OUTPUT_SHAPE[1] / self.PHANTOM_SHAPE[1],
                self.OUTPUT_SHAPE[2] / self.PHANTOM_SHAPE[2],
            )
            resampled = zoom(dfmap_raw, zoom_factors, order=3)
            normalized = (resampled / TSEDataset.DFMAP_NORM_FACTOR).astype(np.float32)

            self._dfmap_cache[subject_name] = normalized
            return normalized

        except Exception as e:
            print(f"Error loading dfmap from {phantom_path}: {e}")
            dfmap = np.zeros(self.OUTPUT_SHAPE, dtype=np.float32)
            self._dfmap_cache[subject_name] = dfmap
            return dfmap

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        """
        Returns:
            kspace: Radial k-space (n_spokes, n_samples, 2) as real-valued array
            mask: Dummy mask placeholder (n_spokes,)
            target: Target image (height, width, 2) as real-valued array
            attrs: Metadata dictionary
            subject_name: Subject identifier
            slice_idx: Slice index
        """
        clean_radial_path, metal_radial_path, slice_idx, subject_name, mask_source_path = self.examples[idx]

        # Determine which files to use based on mode
        if self.mode == 'clean':
            kspace_path = clean_radial_path
            target_path = clean_radial_path
        elif self.mode == 'metal':
            kspace_path = metal_radial_path
            target_path = metal_radial_path
        else:  # 'mar'
            kspace_path = metal_radial_path
            target_path = clean_radial_path

        # Load radial k-space (input)
        kspace_data = self._load_radial_mat_file(kspace_path, slice_idx)
        radial_kspace = kspace_data['radial_kspace']  # (n_spokes, n_samples) complex

        # Load target k-space and reconstruct using NUFFT
        # This ensures target uses same reconstruction method as environment
        target_data = self._load_radial_mat_file(target_path, slice_idx)
        target_kspace = target_data['radial_kspace']  # (n_spokes, n_samples) complex

        # Get trajectory (stored in cache after first load)
        trajectory = target_data.get('trajectory', self._trajectory)
        if trajectory is None:
            raise ValueError(f"Trajectory not found in {target_path}")

        # Reconstruct target from full k-space using NUFFT
        # Returns (400, 200) complex - directly matches Cartesian orientation
        target_image = self._reconstruct_from_full_kspace(target_kspace, trajectory)

        # Store k-space shape
        if self._kspace_shape is None:
            self._kspace_shape = radial_kspace.shape

        # No fixed-factor normalization — model handles normalization internally
        # via NormUnet-style per-instance norm in each cascade CNN.
        # Compute per-sample max_value for SSIM data_range in loss.
        target_mag = np.abs(target_image)
        max_value = float(target_mag.max())

        # Convert to real-valued arrays
        # radial_kspace: (n_spokes, n_samples, 2)
        kspace_real = np.stack([radial_kspace.real, radial_kspace.imag], axis=-1).astype(np.float32)
        # target: (400, 200, 2) - NUFFT reconstructed, directly matches Cartesian
        target_real = np.stack([target_image.real, target_image.imag], axis=-1).astype(np.float32)

        # Load implant mask if requested (for MAR mode)
        implant_mask_slice = None
        if self.load_implant_mask and self.mode in ['metal', 'mar']:
            implant_mask_slice = self._load_implant_mask_slice(
                mask_source_path, subject_name, slice_idx)

        # Load dfmap if requested (for B0 estimation training)
        dfmap_slice = None
        if self.load_dfmap and self.mode in ['metal', 'mar']:
            full_dfmap = self._load_dfmap(mask_source_path, subject_name)
            dfmap_slice = full_dfmap[:, :, slice_idx]  # (400, 200)

        # Attributes
        attrs = {
            'subject_name': subject_name,
            'kspace_path': kspace_path,
            'target_path': target_path,
            'slice_idx': slice_idx,
            'mode': self.mode,
            'data_type': 'radial',
            'max_value': max_value,
            'trajectory': kspace_data.get('trajectory', None),
            'implant_mask': implant_mask_slice,  # None if not loading or clean mode
            'dfmap': dfmap_slice,  # None if not loading or clean mode
        }

        if self.transform is not None:
            return self.transform(
                kspace_real,
                torch.zeros(kspace_real.shape[0]),  # Dummy mask (n_spokes,)
                target_real,
                attrs,
                subject_name,
                slice_idx,
            )

        return (
            kspace_real,
            torch.zeros(kspace_real.shape[0]),  # Dummy mask (n_spokes,)
            target_real,
            attrs,
            subject_name,
            slice_idx,
        )

    @property
    def kspace_shape(self) -> Tuple[int, int]:
        """Return k-space dimensions (n_spokes, n_samples) = (200, 400)."""
        if self._kspace_shape is None and len(self.examples) > 0:
            clean_path, metal_path, slice_idx, _, _ = self.examples[0]
            path = clean_path if self.mode == 'clean' else metal_path
            data = self._load_radial_mat_file(path, slice_idx)
            self._kspace_shape = data['radial_kspace'].shape
        return self._kspace_shape

    def get_trajectory(self) -> np.ndarray:
        """Return the radial trajectory coordinates (n_spokes, n_samples, 2)."""
        if self._trajectory is None and len(self.examples) > 0:
            clean_path, metal_path, slice_idx, _, _ = self.examples[0]
            path = clean_path if self.mode == 'clean' else metal_path
            self._load_radial_mat_file(path, slice_idx)
        return self._trajectory


def create_tse_datasets(
    csv_path: str,
    mode: str = 'clean',
    transform: Optional[Callable] = None,
    num_edge_slices: int = 2,
    normalize: bool = True,
    load_implant_mask: bool = False,
    data_type: str = 'cartesian',
) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """
    Create train, validation, and test datasets.

    Args:
        csv_path: Path to dataset CSV
            - For cartesian: dataset_split.csv (with Cartesian k-space paths)
            - For radial: dataset_split_radial.csv (with radial k-space paths)
        mode: 'clean', 'metal', or 'mar'
        transform: Optional transform to apply
        num_edge_slices: Number of slices to remove from each end
        normalize: Whether to normalize the data
        load_implant_mask: Whether to load implant masks for MAR mode
        data_type: 'cartesian' (default) or 'radial'

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    if data_type == 'cartesian':
        train_data = TSEDataset(csv_path, 'train', mode, transform, num_edge_slices, normalize, load_implant_mask)
        val_data = TSEDataset(csv_path, 'val', mode, transform, num_edge_slices, normalize, load_implant_mask)
        test_data = TSEDataset(csv_path, 'test', mode, transform, num_edge_slices, normalize, load_implant_mask)
    elif data_type == 'radial':
        train_data = RadialTSEDataset(csv_path, 'train', mode, transform, num_edge_slices, normalize, load_implant_mask)
        val_data = RadialTSEDataset(csv_path, 'val', mode, transform, num_edge_slices, normalize, load_implant_mask)
        test_data = RadialTSEDataset(csv_path, 'test', mode, transform, num_edge_slices, normalize, load_implant_mask)
    else:
        raise ValueError(f"Invalid data_type: {data_type}. Must be 'cartesian' or 'radial'")

    return train_data, val_data, test_data


def void_transform(
    kspace: np.ndarray,
    mask: torch.Tensor,
    target: np.ndarray,
    attrs: Dict[str, Any],
    fname: str,
    slice_id: int,
) -> Tuple:
    """Identity transform - returns inputs unchanged."""
    return kspace, mask, target, attrs, fname, slice_id


# Test
if __name__ == "__main__":
    csv_path = "dataset_split.csv"

    print("=" * 60)
    print("Testing TSE DataLoader")
    print("=" * 60)

    # Test clean mode
    print("\n--- Testing 'clean' mode ---")
    train_clean, val_clean, test_clean = create_tse_datasets(
        csv_path, mode='clean', transform=void_transform, num_edge_slices=2
    )

    print(f"\nDataset sizes (clean mode):")
    print(f"  Train: {len(train_clean)} slices")
    print(f"  Val: {len(val_clean)} slices")
    print(f"  Test: {len(test_clean)} slices")

    if len(train_clean) > 0:
        sample = train_clean[0]
        kspace, mask, target, attrs, fname, slice_id = sample
        print(f"\nSample from training set:")
        print(f"  Subject: {fname}")
        print(f"  Slice: {slice_id}")
        print(f"  K-space shape: {kspace.shape} (readout, phase_encode, real/imag)")
        print(f"  Target shape: {target.shape}")
        print(f"  Mode: {attrs['mode']}")

    # Test metal/mar mode (will show warnings if metal paths not available)
    print("\n--- Testing 'mar' mode ---")
    try:
        train_mar, val_mar, test_mar = create_tse_datasets(
            csv_path, mode='mar', transform=void_transform, num_edge_slices=2
        )
        print(f"\nDataset sizes (MAR mode):")
        print(f"  Train: {len(train_mar)} slices")
        print(f"  Val: {len(val_mar)} slices")
        print(f"  Test: {len(test_mar)} slices")
    except Exception as e:
        print(f"MAR mode not available yet (metal paths not populated): {e}")
