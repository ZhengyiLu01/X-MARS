# Copyright (c) 2024
# MA-VarNet: Metal Artifact VarNet for MRI Reconstruction with Metal Artifact Reduction

"""
MA-VarNet Module
================
Unrolled optimization network for MRI reconstruction.
Supports both Cartesian and radial k-space.

Cartesian: Closed-form DC (single-coil, FFT-based)
Radial: Gradient-step DC (single-coil, NUFFT-based via torchkbnufft)

Usage:
    # Cartesian
    model = CartesianMAVarNet(num_cascades=6, hidden_channels=64)
    recon = model(kspace, mask)  # (B, 2, H, W)

    # Radial
    model = RadialMAVarNet(num_cascades=6, hidden_channels=64, cg_iters=5)
    recon = model(kspace_data, trajectory, spoke_mask)  # (B, 2, H, W)
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional: torchkbnufft for differentiable radial NUFFT
try:
    import torchkbnufft as tkbn
    TKBN_AVAILABLE = True
except ImportError:
    TKBN_AVAILABLE = False


# =============================================================================
# Utility Functions
# =============================================================================

def complex_to_chan(x: torch.Tensor) -> torch.Tensor:
    """Convert complex tensor (B, H, W) to real channels (B, 2, H, W)."""
    return torch.stack([x.real, x.imag], dim=1)


def chan_to_complex(x: torch.Tensor) -> torch.Tensor:
    """Convert real channels (B, 2, H, W) to complex tensor (B, H, W)."""
    return torch.complex(x[:, 0], x[:, 1])


def instance_norm_2ch(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    NormUnet-style per-instance normalization grouped by real/imag channel.

    Each sample and each channel (real, imag) is independently normalized to
    zero mean and unit variance. This makes CNN inputs scale-invariant,
    matching the E2E VarNet approach.

    Args:
        x: Input tensor (B, 2, H, W) — real/imag channels

    Returns:
        x_norm: Normalized tensor (B, 2, H, W)
        mean: Per-channel mean (B, 2, 1, 1)
        std: Per-channel std (B, 2, 1, 1)
    """
    B, C, H, W = x.shape  # C=2
    x_flat = x.view(B, C, H * W)
    mean = x_flat.mean(dim=2).view(B, C, 1, 1)
    std = x_flat.std(dim=2).view(B, C, 1, 1).clamp(min=1e-8)
    x_norm = (x - mean) / std
    return x_norm, mean, std


def instance_unnorm_2ch(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Reverse per-instance normalization."""
    return x * std + mean


# =============================================================================
# CNN Building Blocks
# =============================================================================

# =============================================================================
# Post-Cascade Refinement Module
# =============================================================================

class ResBlock(nn.Module):
    """Residual block with two convolutions and skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class RefinementModule(nn.Module):
    """
    U-Net cascade module for VarNet backbone.

    Architecture: 3-level U-Net with progressive channel widening and skip connections.
        - Encoder: head(→ch) → ResBlock → down(→2ch) → ResBlock → down(→4ch) → ResBlock → down → bottleneck(4ch)
        - Decoder: up+skip → ResBlock → up+skip → ResBlock → up+skip → ResBlock → tail
        - Progressive channels (64→128→256) give the bottleneck much more capacity.
        - At 3 downsample levels (8x reduction), a 400px image becomes 50px at bottleneck.

    Uses residual learning: output = input + correction.
    Zero-init tail for stable training.
    """

    def __init__(self, hidden_channels: int = 64, num_levels: int = 3):
        super().__init__()
        ch = hidden_channels

        # Channel sizes at each level: [ch, 2*ch, 4*ch]
        self.enc_channels = [ch * (2 ** i) for i in range(num_levels)]

        # Head: project input (2ch) to hidden_channels
        self.head = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1),
            nn.InstanceNorm2d(ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Encoder path with progressive channel widening
        self.enc_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(num_levels):
            ch_in = self.enc_channels[i]
            ch_out = self.enc_channels[min(i + 1, num_levels - 1)]
            self.enc_blocks.append(ResBlock(ch_in))
            self.downsamples.append(nn.Sequential(
                nn.Conv2d(ch_in, ch_out, 3, stride=2, padding=1),
                nn.InstanceNorm2d(ch_out),
                nn.LeakyReLU(0.2, inplace=True),
            ))

        # Bottleneck (at widest channel size)
        self.bottleneck = ResBlock(self.enc_channels[-1])

        # Decoder path with progressive channel narrowing
        self.upsamples = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(num_levels):
            # Decoder goes in reverse: widest → narrowest
            dec_idx = num_levels - 1 - i
            ch_in = self.enc_channels[min(dec_idx + 1, num_levels - 1)]  # from previous level
            ch_skip = self.enc_channels[dec_idx]  # skip connection channels
            ch_out = self.enc_channels[dec_idx]

            self.upsamples.append(nn.Sequential(
                nn.ConvTranspose2d(ch_in, ch_out, 2, stride=2),
                nn.InstanceNorm2d(ch_out),
                nn.LeakyReLU(0.2, inplace=True),
            ))
            # After concat with skip: ch_out + ch_skip → ch_out
            self.dec_blocks.append(nn.Sequential(
                nn.Conv2d(ch_out + ch_skip, ch_out, 3, padding=1),
                nn.InstanceNorm2d(ch_out),
                nn.LeakyReLU(0.2, inplace=True),
                ResBlock(ch_out),
            ))

        # Tail: project back to 2 channels (real/imag correction)
        self.tail = nn.Conv2d(ch, 2, 1)

        # Zero-initialize tail so refinement starts as identity (output = input + 0).
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Cascade output image (B, 2, H, W)

        Returns:
            Refined image (B, 2, H, W)
        """
        # Normalize input (per-instance, real/imag separate)
        x_norm, mean, std = instance_norm_2ch(x)

        # Head
        h = self.head(x_norm)

        # Encoder — collect skip connections
        skips = []
        for enc_block, downsample in zip(self.enc_blocks, self.downsamples):
            h = enc_block(h)
            skips.append(h)
            h = downsample(h)

        # Bottleneck
        h = self.bottleneck(h)

        # Decoder — fuse with skip connections (reverse order)
        for upsample, dec_block, skip in zip(
            self.upsamples, self.dec_blocks, reversed(skips)
        ):
            h = upsample(h)
            # Handle size mismatch from odd dimensions
            if h.shape != skip.shape:
                h = F.pad(h, [0, skip.shape[3] - h.shape[3],
                              0, skip.shape[2] - h.shape[2]])
            h = torch.cat([h, skip], dim=1)
            h = dec_block(h)

        # Residual correction in normalized space
        out_norm = x_norm + self.tail(h)
        return instance_unnorm_2ch(out_norm, mean, std)


# =============================================================================
# Cartesian MA-VarNet
# =============================================================================

class CartesianDCLayer(nn.Module):
    """
    Closed-form data consistency for single-coil Cartesian MRI.

    Solves: X_out = (M · Y + λ · X_cnn) / (M + λ)
    """

    def __init__(self, init_lambda: float = 0.1):
        super().__init__()
        self.lambda_reg = nn.Parameter(torch.tensor(init_lambda))

    def forward(
        self,
        x_cnn: torch.Tensor,
        kspace: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x_cnn: CNN output image (B, 2, H, W) real/imag
            kspace: Measured k-space (B, 2, H, W) real/imag
            mask: Acquisition mask (B, W) — 1=acquired

        Returns:
            DC-updated image (B, 2, H, W)
        """
        lam = F.softplus(self.lambda_reg)  # Ensure positive

        # Convert to complex
        x_cnn_c = chan_to_complex(x_cnn)  # (B, H, W)
        y_c = chan_to_complex(kspace)  # (B, H, W)

        # FFT of CNN estimate
        X_cnn = torch.fft.fftshift(
            torch.fft.fft2(torch.fft.ifftshift(x_cnn_c, dim=(-2, -1))),
            dim=(-2, -1)
        )

        # Build 2D mask: (B, 1, W) → (B, H, W) broadcast
        M = mask.unsqueeze(1).expand_as(X_cnn).float()  # (B, H, W)

        # Closed-form DC in k-space
        numerator = M * y_c + lam * X_cnn
        denominator = M + lam

        X_out = numerator / denominator

        # IFFT back to image
        x_out = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(X_out, dim=(-2, -1))),
            dim=(-2, -1)
        )

        return complex_to_chan(x_out)


class CartesianVarNetCascade(nn.Module):
    """One unrolled cascade for Cartesian MA-VarNet (U-Net + closed-form DC)."""

    def __init__(self, hidden_channels: int = 30, num_levels: int = 2,
                 init_lambda: float = 0.1):
        super().__init__()
        self.unet = RefinementModule(hidden_channels, num_levels)
        self.dc = CartesianDCLayer(init_lambda)

    def forward(
        self,
        x_k: torch.Tensor,
        kspace: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x_cnn = self.unet(x_k)
        return self.dc(x_cnn, kspace, mask)


class CartesianMAVarNet(nn.Module):
    """
    VarNet for Cartesian MRI reconstruction.

    Uses closed-form data consistency (no CG needed for single-coil Cartesian).
    """

    def __init__(
        self,
        num_cascades: int = 6,
        hidden_channels: int = 64,
        init_lambda: float = 0.1,
        varnet_channels: int = 30,
        varnet_levels: int = 2,
        post_unet: bool = False,
        post_unet_channels: int = 32,
        post_unet_no_residual: bool = False,
        post_unet_arch: str = 'unet',
        **kwargs,
    ):
        super().__init__()
        self.num_cascades = num_cascades
        self.hidden_channels = hidden_channels

        self.cascades = nn.ModuleList([
            CartesianVarNetCascade(varnet_channels, varnet_levels, init_lambda)
            for _ in range(num_cascades)
        ])

        self.post_unet_enabled = post_unet
        if post_unet:
            self.post_unets = nn.ModuleList([
                self._create_post_unet(
                    post_unet_arch, post_unet_channels,
                    residual=(not post_unet_no_residual),
                )
                for _ in range(num_cascades)
            ])

    @staticmethod
    def _create_post_unet(arch: str, channels: int, residual: bool):
        if arch == 'unet':
            from mar_unet import MARUNetSmall
            return MARUNetSmall(
                in_channels=1, out_channels=1,
                base_features=channels,
                bilinear=True, residual=residual, norm_type='in',
            )
        elif arch == 'nafnet':
            from nafnet_post_unet import NAFNetPostUNet
            return NAFNetPostUNet(
                in_channels=1, out_channels=1,
                base_features=channels, residual=residual,
            )
        else:
            raise ValueError(f"Unknown post_unet_arch: {arch!r}")

    def forward(
        self,
        kspace: torch.Tensor,
        mask: torch.Tensor,
        implant_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            kspace: Full k-space data (B, 2, H, W) — real/imag channels
            mask: Acquisition mask (B, W) — binary, 1=acquired
            implant_mask: Unused (kept for API compatibility). Will be removed.

        Returns:
            Reconstructed image (B, 2, H, W) — real/imag channels
        """
        # Initial estimate: zero-fill IFFT
        y_c = chan_to_complex(kspace)  # (B, H, W)
        M = mask.unsqueeze(1).expand_as(y_c).float()
        masked_kspace = y_c * M

        x = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(masked_kspace, dim=(-2, -1))),
            dim=(-2, -1)
        )
        x = complex_to_chan(x)  # (B, 2, H, W)

        # Cascade refinement
        for i, cascade in enumerate(self.cascades):
            x = cascade(x, kspace, mask)
            if self.post_unet_enabled:
                eps = 1e-8
                mag = torch.sqrt(x[:, 0]**2 + x[:, 1]**2 + eps)
                # Normalize → process → denormalize (makes residual scale-proportional)
                p98 = torch.quantile(mag.flatten(1), 0.98, dim=1).view(-1, 1, 1).clamp(min=eps)
                mag_norm = mag / p98
                corrected_norm = self.post_unets[i](mag_norm.unsqueeze(1)).squeeze(1)
                corrected = F.relu(corrected_norm) * p98
                phase = torch.atan2(x[:, 1], x[:, 0])
                x = torch.stack([corrected * torch.cos(phase),
                                 corrected * torch.sin(phase)], dim=1)

        return x


# =============================================================================
# Radial MA-VarNet
# =============================================================================

def conjugate_gradient(
    A_fn,
    b: torch.Tensor,
    x0: torch.Tensor,
    num_iters: int = 5,
) -> torch.Tensor:
    """
    Conjugate gradient solver for Ax = b.

    Args:
        A_fn: Function computing A @ x (takes and returns complex tensor)
        b: Right-hand side (B, H, W) complex
        x0: Initial guess (B, H, W) complex
        num_iters: Number of CG iterations

    Returns:
        Solution x (B, H, W) complex
    """
    x = x0.clone()
    r = b - A_fn(x)
    p = r.clone()
    rs_old = torch.sum(r.conj() * r, dim=(-2, -1), keepdim=True).real

    for _ in range(num_iters):
        Ap = A_fn(p)
        pAp = torch.sum(p.conj() * Ap, dim=(-2, -1), keepdim=True).real
        alpha = rs_old / (pAp + 1e-10)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.sum(r.conj() * r, dim=(-2, -1), keepdim=True).real
        beta = rs_new / (rs_old + 1e-10)
        p = r + beta * p
        rs_old = rs_new

    return x


class RadialDCLayer(nn.Module):
    """
    Normalized gradient-step DC for single-coil radial MRI.

    Performs:
        x_dc = x_cnn - λ * NUFFT^H(D * (NUFFT(x_cnn) - y)) / op_norm

    where D is density compensation and op_norm = ||A^H D A|| estimated via
    a single probe vector.

    Uses forward NUFFT + adjoint NUFFT (2 ops per cascade).
    Requires torchkbnufft for differentiable NUFFT.
    """

    def __init__(self, init_lambda: float = 0.1, cg_iters: int = 5):
        super().__init__()
        if not TKBN_AVAILABLE:
            raise ImportError(
                "torchkbnufft is required for RadialMAVarNet. "
                "Install with: pip install torchkbnufft"
            )
        self.lambda_reg = nn.Parameter(torch.tensor(init_lambda))
        self._nufft_ob = None
        self._adjnufft_ob = None

    def _setup_nufft(self, im_size: Tuple[int, int], device: torch.device):
        """Lazily initialize NUFFT operators."""
        if self._nufft_ob is None or self._nufft_ob.im_size != im_size:
            self._nufft_ob = tkbn.KbNufft(im_size=im_size).to(device)
            self._adjnufft_ob = tkbn.KbNufftAdjoint(im_size=im_size).to(device)

    def forward(
        self,
        x_cnn: torch.Tensor,
        kspace_data: torch.Tensor,
        trajectory: torch.Tensor,
        density: Optional[torch.Tensor] = None,
        op_norm: float = 1.0,
    ) -> torch.Tensor:
        """
        Args:
            x_cnn: CNN output image (B, 2, H, W)
            kspace_data: Acquired radial k-space (B, 1, N_samples) complex
            trajectory: k-space trajectory (2, N_samples)
            density: Density compensation (1, 1, N_samples)
            op_norm: Estimated ||A^H D A|| for gradient normalization

        Returns:
            DC-updated image (B, 2, H, W)
        """
        lam = F.softplus(self.lambda_reg)
        B, _, H, W = x_cnn.shape
        device = x_cnn.device

        self._setup_nufft((H, W), device)

        x_cnn_c = chan_to_complex(x_cnn)  # (B, H, W)
        x_cnn_4d = x_cnn_c.unsqueeze(1)  # (B, 1, H, W)

        traj = trajectory.to(device)

        # Forward NUFFT: image → k-space
        pred_kspace = self._nufft_ob(x_cnn_4d, traj)  # (B, 1, N_samples)

        # K-space residual
        residual = pred_kspace - kspace_data  # (B, 1, N_samples)

        # Apply density compensation
        if density is not None:
            residual = residual * density.to(device)

        # Adjoint NUFFT: k-space residual → image gradient
        grad = self._adjnufft_ob(residual, traj).squeeze(1)  # (B, H, W)

        # Normalize by operator norm so λ ≈ 1 is a stable step size
        grad = grad / max(op_norm, 1e-6)

        # Gradient step: x_dc = x_cnn - λ * grad
        x_out = x_cnn_c - lam * grad

        return complex_to_chan(x_out)


class RadialVarNetCascade(nn.Module):
    """One unrolled cascade for Radial MA-VarNet (U-Net + gradient-step DC)."""

    def __init__(self, hidden_channels: int = 30, num_levels: int = 2,
                 init_lambda: float = 0.1, cg_iters: int = 5):
        super().__init__()
        self.unet = RefinementModule(hidden_channels, num_levels)
        self.dc = RadialDCLayer(init_lambda, cg_iters)

    def forward(
        self,
        x_k: torch.Tensor,
        kspace_data: torch.Tensor,
        trajectory: torch.Tensor,
        density: Optional[torch.Tensor],
        op_norm: float = 1.0,
    ) -> torch.Tensor:
        x_cnn = self.unet(x_k)
        return self.dc(x_cnn, kspace_data, trajectory, density, op_norm)


class RadialMAVarNet(nn.Module):
    """
    VarNet for radial MRI reconstruction.

    Uses gradient-step data consistency with torchkbnufft for differentiable NUFFT.
    """

    def __init__(
        self,
        num_cascades: int = 6,
        hidden_channels: int = 64,
        init_lambda: float = 0.1,
        cg_iters: int = 5,
        im_size: Tuple[int, int] = (400, 200),
        n_spokes: int = 200,
        n_samples: int = 400,
        varnet_channels: int = 30,
        varnet_levels: int = 2,
        post_unet: bool = False,
        post_unet_channels: int = 32,
        post_unet_no_residual: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.num_cascades = num_cascades
        self.hidden_channels = hidden_channels
        self.im_size = im_size
        self.n_spokes = n_spokes
        self.n_samples = n_samples

        self.cascades = nn.ModuleList([
            RadialVarNetCascade(varnet_channels, varnet_levels, init_lambda,
                                cg_iters)
            for _ in range(num_cascades)
        ])

        self.post_unet_enabled = post_unet
        if post_unet:
            from mar_unet import MARUNetSmall
            self.post_unets = nn.ModuleList([
                MARUNetSmall(
                    in_channels=1, out_channels=1,
                    base_features=post_unet_channels,
                    bilinear=True,
                    residual=(not post_unet_no_residual),
                    norm_type='in',
                )
                for _ in range(num_cascades)
            ])

        # Pre-compute full trajectory (all spokes, golden angle)
        # Will be overridden if trajectory is passed at forward time
        self._register_default_trajectory()

        # Cached density compensation for full trajectory (computed lazily)
        self._full_dcomp = None  # (n_spokes * n_samples,)

    def _register_default_trajectory(self):
        """Register default radial trajectory as buffer (placeholder).

        This generates a synthetic trajectory that may not match the actual
        data acquisition. Call set_data_trajectory() with the real trajectory
        from the dataset before training.
        """
        angles = torch.arange(self.n_spokes, dtype=torch.float32) * (math.pi / self.n_spokes)
        t = torch.linspace(-0.5, 0.5, self.n_samples, dtype=torch.float32)

        # Build trajectory: (2, n_spokes * n_samples)
        kx = torch.outer(torch.cos(angles), t).reshape(-1) * 2 * math.pi
        ky = torch.outer(torch.sin(angles), t).reshape(-1) * 2 * math.pi
        trajectory = torch.stack([kx, ky], dim=0)  # (2, n_spokes * n_samples)

        self.register_buffer('default_trajectory', trajectory)

    def set_data_trajectory(self, trajectory_np: 'np.ndarray'):
        """Set trajectory from actual data, replacing the synthetic default.

        Args:
            trajectory_np: Trajectory from HDF5 data, shape (n_spokes, n_samples, 2)
                           with values in [-0.5, 0.5]. Last dim is (kx, ky).
        """
        import numpy as np
        # Convert (n_spokes, n_samples, 2) in [-0.5, 0.5]
        # to torchkbnufft format: (2, n_spokes*n_samples) in [-pi, pi]
        traj_flat = trajectory_np.reshape(-1, 2).astype(np.float32)
        traj_scaled = traj_flat * 2 * np.pi  # scale to [-pi, pi]
        traj_torch = torch.from_numpy(traj_scaled.T.copy())  # (2, N)

        # Replace the buffer
        self.default_trajectory = traj_torch.to(self.default_trajectory.device)

        # Reset cached density compensation (computed for old trajectory)
        self._full_dcomp = None

    def forward(
        self,
        kspace_data: torch.Tensor,
        trajectory: torch.Tensor,
        spoke_mask: torch.Tensor,
        implant_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            kspace_data: Full radial k-space (B, 2, n_spokes, n_samples) — channels-first real/imag
            trajectory: Full trajectory (2, n_spokes * n_samples)
            spoke_mask: Acquisition mask (B, n_spokes) — binary, 1=acquired
            implant_mask: Unused (kept for API compatibility). Will be removed.

        Returns:
            Reconstructed image (B, 2, H, W)
        """
        B = kspace_data.shape[0]
        device = kspace_data.device

        # Convert kspace to complex: (B, n_spokes, n_samples)
        kspace_c = torch.complex(kspace_data[:, 0], kspace_data[:, 1])

        # Select acquired spokes
        acquired_idx = torch.where(spoke_mask[0] > 0.5)[0]

        # Extract acquired k-space samples
        acquired_kspace = kspace_c[:, acquired_idx, :]  # (B, n_acquired, n_samples)
        acquired_kspace_flat = acquired_kspace.reshape(B, 1, -1)  # (B, 1, n_acquired*n_samples)

        # Extract corresponding trajectory points
        traj_full = trajectory.to(device)
        traj_reshaped = traj_full.reshape(2, self.n_spokes, self.n_samples)
        traj_acquired = traj_reshaped[:, acquired_idx, :]  # (2, n_acquired, n_samples)
        traj_acquired_flat = traj_acquired.reshape(2, -1)  # (2, n_acquired*n_samples)

        # Initial estimate: NUFFT adjoint of acquired data
        if not TKBN_AVAILABLE:
            raise ImportError("torchkbnufft required for RadialMAVarNet")

        nufft = tkbn.KbNufft(im_size=self.im_size).to(device)
        adjnufft = tkbn.KbNufftAdjoint(im_size=self.im_size).to(device)

        # Get density compensation: precompute for full trajectory once, then
        # sub-select per spoke. Avoids expensive Pipe iterations every forward pass.
        if self._full_dcomp is None:
            dcomp_raw = tkbn.calc_density_compensation_function(
                traj_full, im_size=self.im_size, num_iterations=10
            )
            # Ensure real-valued (some versions return complex with zero imag)
            if dcomp_raw.is_complex():
                dcomp_raw = dcomp_raw.real
            # Flatten and verify element count matches trajectory
            dcomp_flat = dcomp_raw.reshape(-1)
            expected_pts = self.n_spokes * self.n_samples
            if dcomp_flat.shape[0] != expected_pts:
                raise RuntimeError(
                    f"Density compensation has {dcomp_flat.shape[0]} elements "
                    f"(raw shape {tuple(dcomp_raw.shape)}, complex={dcomp_raw.is_complex()}), "
                    f"expected {expected_pts} "
                    f"(n_spokes={self.n_spokes} x n_samples={self.n_samples})"
                )
            self._full_dcomp = dcomp_flat  # (n_spokes * n_samples,)
        full_dcomp = self._full_dcomp.to(device)
        # Reshape to (n_spokes, n_samples), select acquired, flatten back
        dcomp_per_spoke = full_dcomp.reshape(self.n_spokes, self.n_samples)
        dcomp_acquired = dcomp_per_spoke[acquired_idx, :]  # (n_acquired, n_samples)
        dcomp = dcomp_acquired.reshape(1, 1, -1)  # (1, 1, n_acquired*n_samples)

        # Estimate ||A^H D A|| via single probe vector for gradient normalization.
        with torch.no_grad():
            probe = torch.randn(1, 1, *self.im_size, dtype=torch.complex64, device=device)
            Ap = nufft(probe, traj_acquired_flat)
            ADAp = adjnufft(Ap * dcomp, traj_acquired_flat)
            op_norm = (ADAp.norm() / probe.norm()).item()

        # Use density-compensated adjoint for initial estimate
        x_init = adjnufft(acquired_kspace_flat * dcomp, traj_acquired_flat)  # (B, 1, H, W)
        x = complex_to_chan(x_init.squeeze(1))  # (B, 2, H, W)

        # Cascade refinement
        for i, cascade in enumerate(self.cascades):
            x = cascade(x, acquired_kspace_flat, traj_acquired_flat, dcomp, op_norm)
            if self.post_unet_enabled:
                eps = 1e-8
                mag = torch.sqrt(x[:, 0]**2 + x[:, 1]**2 + eps)
                p98 = torch.quantile(mag.flatten(1), 0.98, dim=1).view(-1, 1, 1).clamp(min=eps)
                mag_norm = mag / p98
                corrected_norm = self.post_unets[i](mag_norm.unsqueeze(1)).squeeze(1)
                corrected = F.relu(corrected_norm) * p98
                phase = torch.atan2(x[:, 1], x[:, 0])
                x = torch.stack([corrected * torch.cos(phase),
                                 corrected * torch.sin(phase)], dim=1)

        return x


# =============================================================================
# Loss Functions
# =============================================================================

class SSIMLoss(nn.Module):
    """Differentiable SSIM loss (1 - SSIM)."""

    def __init__(self, win_size: int = 7, k1: float = 0.01, k2: float = 0.03):
        super().__init__()
        self.win_size = win_size
        self.k1 = k1
        self.k2 = k2

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                data_range: float = 1.0) -> torch.Tensor:
        """
        Args:
            pred: Predicted image (B, 1, H, W)
            target: Target image (B, 1, H, W)
            data_range: Maximum value (default 1.0 for normalized images)

        Returns:
            Scalar loss (1 - SSIM)
        """
        C1 = (self.k1 * data_range) ** 2
        C2 = (self.k2 * data_range) ** 2

        # Create uniform window
        window = torch.ones(1, 1, self.win_size, self.win_size, device=pred.device, dtype=pred.dtype)
        window = window / (self.win_size ** 2)

        mu_pred = F.conv2d(pred, window, padding=self.win_size // 2)
        mu_target = F.conv2d(target, window, padding=self.win_size // 2)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_cross = mu_pred * mu_target

        sigma_pred_sq = F.conv2d(pred ** 2, window, padding=self.win_size // 2) - mu_pred_sq
        sigma_target_sq = F.conv2d(target ** 2, window, padding=self.win_size // 2) - mu_target_sq
        sigma_cross = F.conv2d(pred * target, window, padding=self.win_size // 2) - mu_cross

        ssim_map = ((2 * mu_cross + C1) * (2 * sigma_cross + C2)) / \
                   ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))

        return 1.0 - ssim_map.mean()


class MAVarNetLoss(nn.Module):
    """
    Combined loss for MA-VarNet training.

    L = λ_img * L1(|x_pred|, x_target)
      + λ_ssim * (1 - SSIM(|x_pred|, x_target))
      + λ_k * ||M · (F(x_pred) - F(x_target))||_2^2
    """

    def __init__(
        self,
        lambda_img: float = 1.0,
        lambda_ssim: float = 0.3,
        lambda_k: float = 0.1,
    ):
        super().__init__()
        self.lambda_img = lambda_img
        self.lambda_ssim = lambda_ssim
        self.lambda_k = lambda_k
        self.ssim_loss = SSIMLoss()

    def forward(
        self,
        x_pred: torch.Tensor,
        x_target: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            x_pred: Predicted image (B, 2, H, W)
            x_target: Target image (B, 2, H, W)
            mask: Acquisition mask (B, W) for Cartesian

        Returns:
            (total_loss, loss_dict)
        """
        # Compute magnitude images
        pred_mag = torch.sqrt(x_pred[:, 0] ** 2 + x_pred[:, 1] ** 2 + 1e-8)  # (B, H, W)
        target_mag = torch.sqrt(x_target[:, 0] ** 2 + x_target[:, 1] ** 2 + 1e-8)  # (B, H, W)

        # Normalize per sample for SSIM
        norm_val = target_mag.flatten(1).max(dim=1).values.clamp(min=1e-8).view(-1, 1, 1)
        pred_norm = pred_mag / norm_val
        target_norm = target_mag / norm_val

        # L1 image loss
        l_img = F.l1_loss(pred_norm, target_norm)

        # SSIM loss
        actual_range = target_norm.flatten(1).max(dim=1).values.clamp(min=1e-8).mean()
        l_ssim = self.ssim_loss(
            pred_norm.unsqueeze(1),
            target_norm.unsqueeze(1),
            data_range=actual_range,
        )

        # K-space loss (Cartesian only)
        l_k = torch.tensor(0.0, device=x_pred.device)
        if self.lambda_k > 0:
            pred_c = chan_to_complex(x_pred)
            target_c = chan_to_complex(x_target)
            pred_k = torch.fft.fftshift(
                torch.fft.fft2(torch.fft.ifftshift(pred_c, dim=(-2, -1))),
                dim=(-2, -1)
            )
            target_k = torch.fft.fftshift(
                torch.fft.fft2(torch.fft.ifftshift(target_c, dim=(-2, -1))),
                dim=(-2, -1)
            )

            # Acquisition mask only (no trust weighting)
            M = mask.unsqueeze(1).expand_as(pred_k).float()  # (B, H, W)

            diff = torch.abs(pred_k - target_k) * M
            # Per-sample normalization: divide by target k-space energy
            target_energy = torch.mean(
                torch.abs(target_k).pow(2).flatten(1), dim=1
            ).clamp(min=1e-8)  # (B,)
            diff_energy = torch.mean(diff.pow(2).flatten(1), dim=1)  # (B,)
            l_k = (diff_energy / target_energy).mean()

        total = (self.lambda_img * l_img + self.lambda_ssim * l_ssim
                 + self.lambda_k * l_k)

        loss_dict = {
            'total': total.item(),
            'img': l_img.item(),
            'ssim': l_ssim.item(),
            'kspace': l_k.item(),
        }

        return total, loss_dict


# =============================================================================
# Checkpoint Compatibility
# =============================================================================

def migrate_state_dict(state_dict: dict) -> dict:
    """Migrate old checkpoint state_dict keys to current naming.

    Handles renames from older versions and drops keys for removed modules.
    """
    KEY_RENAMES = [
        # RefinementModule — old conditioning paths
        ('.head_with_mask.', '.head.'),
        ('.head_without_mask.', '.head.'),
        ('.head_with_cond.', '.head.'),
        ('.head_without_cond.', '.head.'),
    ]

    DROP_PREFIXES = [
        'refinement.',          # removed post-cascade refinement
        'refinement_passes.',   # removed multi-pass refinement
        'dc_weight_net.',       # removed LearnableDCWeight
        'b0_estimator.',        # removed B0 estimation
        # 'post_unet.' removed — PostUNet is now a supported feature
    ]

    # Also drop any key containing these substrings (B0-aware DC params)
    DROP_SUBSTRINGS = [
        'phase_scale',          # B0AwareDCLayer params
    ]

    new_sd = {}
    for key, val in state_dict.items():
        # Drop removed modules
        if any(key.startswith(p) for p in DROP_PREFIXES):
            continue

        # Drop B0-related params
        if any(s in key for s in DROP_SUBSTRINGS):
            continue

        # Rename keys
        new_key = key
        for old, new in KEY_RENAMES:
            if old in new_key:
                new_key = new_key.replace(old, new)
                break  # only one rename per key

        new_sd[new_key] = val

    return new_sd


# =============================================================================
# Factory Function
# =============================================================================

def get_ma_varnet(
    data_type: str = 'cartesian',
    num_cascades: int = 6,
    hidden_channels: int = 64,
    init_lambda: float = 0.1,
    cg_iters: int = 5,
    im_size: Tuple[int, int] = (400, 200),
    n_spokes: int = 200,
    n_samples: int = 400,
    varnet_channels: int = 30,
    varnet_levels: int = 2,
    post_unet: bool = False,
    post_unet_channels: int = 32,
    post_unet_no_residual: bool = False,
    post_unet_arch: str = 'unet',
    **kwargs,
) -> nn.Module:
    """
    Factory function to create MA-VarNet model.

    Args:
        data_type: 'cartesian' or 'radial'
        num_cascades: Number of unrolled cascades
        hidden_channels: CNN hidden channel dimension
        init_lambda: Initial DC regularization weight
        cg_iters: CG iterations (radial only)
        im_size: Image dimensions (radial only)
        n_spokes: Number of radial spokes (radial only)
        n_samples: Samples per spoke (radial only)
        varnet_channels: Hidden channels for VarNet U-Net cascade (default 30)
        varnet_levels: U-Net downsample levels for VarNet cascade (default 2)
        post_unet: Add PostUNet inside each cascade for magnitude-domain artifact reduction
        post_unet_channels: Base features for PostUNet (default 32)
        post_unet_no_residual: Disable residual connection in PostUNet
        post_unet_arch: PostUNet architecture ('unet' or 'nafnet')

    Returns:
        CartesianMAVarNet or RadialMAVarNet
    """
    if data_type == 'cartesian':
        return CartesianMAVarNet(
            num_cascades=num_cascades,
            hidden_channels=hidden_channels,
            init_lambda=init_lambda,
            varnet_channels=varnet_channels,
            varnet_levels=varnet_levels,
            post_unet=post_unet,
            post_unet_channels=post_unet_channels,
            post_unet_no_residual=post_unet_no_residual,
            post_unet_arch=post_unet_arch,
        )
    elif data_type == 'radial':
        return RadialMAVarNet(
            num_cascades=num_cascades,
            hidden_channels=hidden_channels,
            init_lambda=init_lambda,
            cg_iters=cg_iters,
            im_size=im_size,
            n_spokes=n_spokes,
            n_samples=n_samples,
            varnet_channels=varnet_channels,
            varnet_levels=varnet_levels,
            post_unet=post_unet,
            post_unet_channels=post_unet_channels,
            post_unet_no_residual=post_unet_no_residual,
        )
    else:
        raise ValueError(f"Unknown data_type: {data_type}. Must be 'cartesian' or 'radial'.")
