"""
FI-VarNet (Feature-Image VarNet) for single-coil MRI reconstruction.

Key innovation: Instead of operating on 2-channel complex images throughout
(like E2E-VarNet), FI-VarNet uses N-channel feature space (default 32) in the
first half of cascades, then decodes to 2-channel image space for the second half.

Architecture:
    Input k-space → Zero-fill IFFT → Encoder(2ch → Nch) →
      [Feature Cascade 1..F: Feature DC + NormUnet(Nch→Nch)] →
      Decoder(Nch → 2ch) →
      [Image Cascade 1..I: Standard DC + NormUnet(2ch→2ch)] →
      IFFT → Output image

Cartesian: FFT-based gradient-step DC.
Radial: NUFFT-based gradient-step DC (requires torchkbnufft).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse all utility functions and building blocks from e2e_varnet
from .e2e_varnet import (
    complex_to_chan,
    chan_to_complex,
    fft2c,
    ifft2c,
    ConvBlock,
    TransposeConvBlock,
    Unet,
    NormUnet,
    VarNetBlock,
    RadialVarNetBlock,
)

try:
    import torchkbnufft as tkbn
    TKBN_AVAILABLE = True
except ImportError:
    TKBN_AVAILABLE = False


# =============================================================================
# Feature-Space NormUnet
# =============================================================================

class FeatureNormUnet(nn.Module):
    """U-Net with input instance normalization for N-channel feature space.

    Unlike the standard NormUnet which groups channels into 2 (real/imag),
    this normalizes globally across all channels — appropriate for learned
    feature representations where there is no real/imag distinction.
    """

    def __init__(
        self,
        chans: int = 18,
        num_pools: int = 4,
        in_chans: int = 32,
        out_chans: int = 32,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        self.num_pools = num_pools
        self.unet = Unet(in_chans, out_chans, chans, num_pools, drop_prob)

    def norm(self, x: torch.Tensor):
        """Global instance normalization across all channels and spatial dims."""
        b = x.shape[0]
        x_flat = x.view(b, -1)
        mean = x_flat.mean(dim=1).view(b, 1, 1, 1)
        std = x_flat.std(dim=1).view(b, 1, 1, 1)
        return (x - mean) / (std + 1e-11), mean, std

    def unnorm(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        return x * std + mean

    def pad(self, x: torch.Tensor):
        """Pad spatial dims to multiples of 2^num_pools."""
        _, _, h, w = x.shape
        mult = 2 ** self.num_pools
        pad_h = (mult - h % mult) % mult
        pad_w = (mult - w % mult) % mult
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')
        return x, pad_h, pad_w

    def unpad(self, x: torch.Tensor, pad_h: int, pad_w: int):
        if pad_h > 0:
            x = x[:, :, :-pad_h, :]
        if pad_w > 0:
            x = x[:, :, :, :-pad_w]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, mean, std = self.norm(x)
        x, pad_h, pad_w = self.pad(x)
        x = self.unet(x)
        x = self.unpad(x, pad_h, pad_w)
        x = self.unnorm(x, mean, std)
        return x


# =============================================================================
# Encoder / Decoder
# =============================================================================

class FeatureEncoder(nn.Module):
    """Encode 2-channel complex image to N-channel feature space.

    Single 5x5 conv (paper spec), zero-initialized for identity-like start.
    """

    def __init__(self, in_chans: int = 2, feat_chans: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(in_chans, feat_chans, kernel_size=5, padding=2)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FeatureDecoder(nn.Module):
    """Decode N-channel features back to 2-channel complex image.

    Single 5x5 conv (paper spec), zero-initialized for identity-like start.
    """

    def __init__(self, feat_chans: int = 32, out_chans: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(feat_chans, out_chans, kernel_size=5, padding=2)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# =============================================================================
# Feature Cascade Block (Cartesian)
# =============================================================================

class FeatureVarNetBlock(nn.Module):
    """Single feature-domain VarNet cascade with projected DC.

    Since features live in N-channel space and DC operates in 2-channel k-space,
    we use lightweight 1x1 projections to bridge the domains:

        features → feat_to_img → image → FFT → DC gradient → IFFT → img_to_feat → features

    Update rule:
        f_out = f_current - img_to_feat(IFFT(dc_grad)) - UNet(f_current)
    """

    def __init__(self, feat_chans: int, chans: int, pools: int, drop_prob: float = 0.0):
        super().__init__()
        self.model = FeatureNormUnet(chans, pools, in_chans=feat_chans, out_chans=feat_chans, drop_prob=drop_prob)
        self.dc_weight = nn.Parameter(torch.ones(1))
        # Lightweight 1x1 projections for DC
        self.feat_to_img = nn.Conv2d(feat_chans, 2, kernel_size=1)
        self.img_to_feat = nn.Conv2d(2, feat_chans, kernel_size=1)

    def forward(
        self,
        features: torch.Tensor,
        ref_kspace: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features: (B, N, H, W) current feature estimate
            ref_kspace: (B, H, W) complex — measured (zero-filled) k-space
            mask: (B, H, W) bool — acquisition mask

        Returns:
            (B, N, H, W) — updated feature estimate
        """
        # DC gradient: project to image, compute DC in k-space, project back
        img_2ch = self.feat_to_img(features)            # (B, 2, H, W)
        img_c = chan_to_complex(img_2ch)                 # (B, H, W) complex
        kspace = fft2c(img_c)

        zero = torch.zeros(1, 1, 1, device=kspace.device, dtype=kspace.dtype)
        dc_grad = torch.where(mask, kspace - ref_kspace, zero) * self.dc_weight
        dc_img = ifft2c(dc_grad)
        dc_feat = self.img_to_feat(complex_to_chan(dc_img))  # (B, N, H, W)

        # CNN regularization in feature space
        correction = self.model(features)                # (B, N, H, W)

        return features - dc_feat - correction


# =============================================================================
# Full FI-VarNet (Cartesian)
# =============================================================================

class FIVarNet(nn.Module):
    """Feature-Image Variational Network for single-coil Cartesian MRI.

    First half of cascades operates in N-channel feature space (higher
    representational capacity), second half in standard 2-channel image space.

    Args:
        num_cascades: Total number of unrolled cascades (default: 12).
        feat_cascades: Number of feature-domain cascades (default: 6).
        feat_chans: Feature space channels (default: 32).
        chans: U-Net base channels (default: 18).
        pools: U-Net pooling layers / depth (default: 4).
        drop_prob: Dropout probability.
    """

    def __init__(
        self,
        num_cascades: int = 12,
        feat_cascades: int = 6,
        feat_chans: int = 32,
        chans: int = 18,
        pools: int = 4,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        assert feat_cascades <= num_cascades, \
            f"feat_cascades ({feat_cascades}) must be <= num_cascades ({num_cascades})"

        self.feat_cascades_count = feat_cascades
        img_cascades = num_cascades - feat_cascades

        # Encoder: 2ch → Nch
        self.encoder = FeatureEncoder(2, feat_chans)

        # Feature cascades (N-channel)
        self.feature_cascades = nn.ModuleList([
            FeatureVarNetBlock(feat_chans, chans, pools, drop_prob)
            for _ in range(feat_cascades)
        ])

        # Decoder: Nch → 2ch
        self.decoder = FeatureDecoder(feat_chans, 2)

        # Image cascades (standard 2-channel VarNetBlock)
        self.image_cascades = nn.ModuleList([
            VarNetBlock(NormUnet(chans, pools, drop_prob=drop_prob))
            for _ in range(img_cascades)
        ])

    def forward(
        self,
        kspace: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            kspace: Full k-space data (B, 2, H, W) — real/imag channels.
            mask: Acquisition mask (B, W) — binary, 1=acquired, 0=not.

        Returns:
            Reconstructed image (B, 2, H, W) — real/imag channels.
        """
        # Convert to complex and apply mask
        y_c = chan_to_complex(kspace)                   # (B, H, W) complex
        M = mask.unsqueeze(1).expand_as(y_c)            # (B, H, W)
        ref_kspace = y_c * M                            # zero-filled measured k-space
        mask_bool = M.bool()

        # Initial image estimate
        img = ifft2c(ref_kspace)                        # (B, H, W) complex

        # Encode to feature space
        features = self.encoder(complex_to_chan(img))    # (B, N, H, W)

        # Feature cascades
        for cascade in self.feature_cascades:
            features = cascade(features, ref_kspace, mask_bool)

        # Decode back to image space → k-space for image cascades
        img_kspace = fft2c(chan_to_complex(self.decoder(features)))

        # Image cascades (standard VarNet)
        for cascade in self.image_cascades:
            img_kspace = cascade(img_kspace, ref_kspace, mask_bool)

        # IFFT to image domain
        return complex_to_chan(ifft2c(img_kspace))      # (B, 2, H, W)


# =============================================================================
# Radial Feature Cascade Block
# =============================================================================

class RadialFeatureVarNetBlock(nn.Module):
    """Single feature-domain VarNet cascade with NUFFT-based projected DC.

    Same idea as FeatureVarNetBlock, but DC uses NUFFT for radial trajectories:
        features → feat_to_img → NUFFT forward → residual → NUFFT adjoint → img_to_feat
    """

    def __init__(self, feat_chans: int, chans: int, pools: int, im_size: tuple, drop_prob: float = 0.0):
        super().__init__()
        if not TKBN_AVAILABLE:
            raise ImportError("torchkbnufft required for RadialFeatureVarNetBlock")
        self.model = FeatureNormUnet(chans, pools, in_chans=feat_chans, out_chans=feat_chans, drop_prob=drop_prob)
        self.dc_weight = nn.Parameter(torch.ones(1))
        self.feat_to_img = nn.Conv2d(feat_chans, 2, kernel_size=1)
        self.img_to_feat = nn.Conv2d(2, feat_chans, kernel_size=1)
        self.im_size = im_size
        self._nufft = None
        self._adjnufft = None

    def _setup_nufft(self, device: torch.device):
        if self._nufft is None:
            self._nufft = tkbn.KbNufft(im_size=self.im_size).to(device)
            self._adjnufft = tkbn.KbNufftAdjoint(im_size=self.im_size).to(device)

    def forward(
        self,
        features: torch.Tensor,
        kspace_ref: torch.Tensor,
        trajectory: torch.Tensor,
        dcomp: torch.Tensor,
        op_norm: float,
    ) -> torch.Tensor:
        """
        Args:
            features: (B, N, H, W) current feature estimate
            kspace_ref: (B, 1, K) acquired k-space (complex)
            trajectory: (2, K) trajectory points
            dcomp: (1, 1, K) density compensation
            op_norm: ||A^H D A|| normalization factor

        Returns:
            (B, N, H, W) — updated feature estimate
        """
        self._setup_nufft(features.device)

        # DC gradient: project features to 2ch image, apply NUFFT DC, project back
        img_2ch = self.feat_to_img(features)             # (B, 2, H, W)
        img_c = chan_to_complex(img_2ch)                  # (B, H, W) complex
        img_4d = img_c.unsqueeze(1)                       # (B, 1, H, W)

        pred_k = self._nufft(img_4d, trajectory)          # (B, 1, K)
        residual = (pred_k - kspace_ref) * dcomp
        grad = self._adjnufft(residual, trajectory).squeeze(1)  # (B, H, W)
        grad = grad / max(op_norm, 1e-6)

        dc_feat = self.img_to_feat(complex_to_chan(self.dc_weight * grad))  # (B, N, H, W)

        # CNN regularization in feature space
        correction = self.model(features)                 # (B, N, H, W)

        return features - dc_feat - correction


# =============================================================================
# Full Radial FI-VarNet
# =============================================================================

class RadialFIVarNet(nn.Module):
    """Feature-Image Variational Network for single-coil radial MRI.

    NUFFT-based gradient-step DC. First half operates in feature space,
    second half in image space.

    Args:
        num_cascades: Total number of unrolled cascades.
        feat_cascades: Number of feature-domain cascades.
        feat_chans: Feature space channels.
        chans: U-Net base channels.
        pools: U-Net pooling depth.
        im_size: Reconstructed image size (H, W).
        n_spokes: Total number of radial spokes.
        n_samples: Samples per spoke.
        drop_prob: Dropout probability.
    """

    def __init__(
        self,
        num_cascades: int = 12,
        feat_cascades: int = 6,
        feat_chans: int = 32,
        chans: int = 18,
        pools: int = 2,
        im_size: tuple = (400, 200),
        n_spokes: int = 200,
        n_samples: int = 400,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        if not TKBN_AVAILABLE:
            raise ImportError("torchkbnufft required for RadialFIVarNet")
        assert feat_cascades <= num_cascades

        self.im_size = im_size
        self.n_spokes = n_spokes
        self.n_samples = n_samples
        self.feat_cascades_count = feat_cascades

        # Encoder / Decoder
        self.encoder = FeatureEncoder(2, feat_chans)
        self.decoder = FeatureDecoder(feat_chans, 2)

        # Feature cascades (N-channel, NUFFT DC)
        self.feature_cascades = nn.ModuleList([
            RadialFeatureVarNetBlock(feat_chans, chans, pools, im_size, drop_prob)
            for _ in range(feat_cascades)
        ])

        # Image cascades (2-channel, NUFFT DC)
        img_cascades = num_cascades - feat_cascades
        self.image_cascades = nn.ModuleList([
            RadialVarNetBlock(
                NormUnet(chans, pools, drop_prob=drop_prob),
                im_size=im_size,
            )
            for _ in range(img_cascades)
        ])

        # Default trajectory (placeholder)
        self._register_default_trajectory()
        self._full_dcomp = None

    def _register_default_trajectory(self):
        """Register synthetic default trajectory as buffer."""
        angles = torch.arange(self.n_spokes, dtype=torch.float32) * (math.pi / self.n_spokes)
        t = torch.linspace(-0.5, 0.5, self.n_samples, dtype=torch.float32)
        kx = torch.outer(torch.cos(angles), t).reshape(-1) * 2 * math.pi
        ky = torch.outer(torch.sin(angles), t).reshape(-1) * 2 * math.pi
        trajectory = torch.stack([kx, ky], dim=0)
        self.register_buffer('default_trajectory', trajectory)

    def set_data_trajectory(self, trajectory_np):
        """Set trajectory from actual data (n_spokes, n_samples, 2) in [-0.5, 0.5]."""
        import numpy as np
        traj_flat = trajectory_np.reshape(-1, 2).astype(np.float32)
        traj_scaled = traj_flat * 2 * np.pi
        traj_torch = torch.from_numpy(traj_scaled.T.copy())
        self.default_trajectory = traj_torch.to(self.default_trajectory.device)
        self._full_dcomp = None

    def forward(
        self,
        kspace_data: torch.Tensor,
        trajectory: torch.Tensor,
        spoke_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            kspace_data: Full radial k-space (B, 2, n_spokes, n_samples)
            trajectory: Full trajectory (2, n_spokes * n_samples)
            spoke_mask: Acquisition mask (B, n_spokes) — binary, 1=acquired

        Returns:
            Reconstructed image (B, 2, H, W)
        """
        B = kspace_data.shape[0]
        device = kspace_data.device

        # Convert to complex and select acquired spokes
        kspace_c = torch.complex(kspace_data[:, 0], kspace_data[:, 1])
        acquired_idx = torch.where(spoke_mask[0] > 0.5)[0]

        acquired_kspace = kspace_c[:, acquired_idx, :]
        acquired_kspace_flat = acquired_kspace.reshape(B, 1, -1)

        # Acquired trajectory
        traj_full = trajectory.to(device)
        traj_reshaped = traj_full.reshape(2, self.n_spokes, self.n_samples)
        traj_acquired = traj_reshaped[:, acquired_idx, :].reshape(2, -1)

        # Density compensation
        if self._full_dcomp is None:
            dcomp_raw = tkbn.calc_density_compensation_function(
                traj_full, im_size=self.im_size, num_iterations=10
            )
            if dcomp_raw.is_complex():
                dcomp_raw = dcomp_raw.real
            self._full_dcomp = dcomp_raw.reshape(-1)
        full_dcomp = self._full_dcomp.to(device)
        dcomp_per_spoke = full_dcomp.reshape(self.n_spokes, self.n_samples)
        dcomp = dcomp_per_spoke[acquired_idx, :].reshape(1, 1, -1)

        # Operator norm
        adjnufft = tkbn.KbNufftAdjoint(im_size=self.im_size).to(device)
        nufft = tkbn.KbNufft(im_size=self.im_size).to(device)
        with torch.no_grad():
            probe = torch.randn(1, 1, *self.im_size, dtype=torch.complex64, device=device)
            Ap = nufft(probe, traj_acquired)
            ADAp = adjnufft(Ap * dcomp, traj_acquired)
            op_norm = (ADAp.norm() / probe.norm()).item()

        # Initial estimate: density-compensated NUFFT adjoint
        x_init = adjnufft(acquired_kspace_flat * dcomp, traj_acquired)
        x = complex_to_chan(x_init.squeeze(1))  # (B, 2, H, W)

        # Encode to feature space
        features = self.encoder(x)  # (B, N, H, W)

        # Feature cascades
        for cascade in self.feature_cascades:
            features = cascade(features, acquired_kspace_flat, traj_acquired, dcomp, op_norm)

        # Decode to image space
        x = self.decoder(features)  # (B, 2, H, W)

        # Image cascades (operate in image domain for radial)
        for cascade in self.image_cascades:
            x = cascade(x, acquired_kspace_flat, traj_acquired, dcomp, op_norm)

        return x


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("FI-VarNet Smoke Test")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- Cartesian test ---
    print("\n--- Cartesian FI-VarNet ---")
    model = FIVarNet(
        num_cascades=12,
        feat_cascades=6,
        feat_chans=32,
        chans=18,
        pools=2,
    ).to(device)

    B, H, W = 2, 200, 400
    kspace = torch.randn(B, 2, H, W, device=device)
    mask = torch.ones(B, W, device=device)
    mask[:, ::2] = 0  # 2x undersampling

    out = model(kspace, mask)
    print(f"  Input:  kspace {tuple(kspace.shape)}, mask {tuple(mask.shape)}")
    print(f"  Output: {tuple(out.shape)}")
    assert out.shape == (B, 2, H, W), f"Expected (B, 2, H, W), got {out.shape}"

    # Parameter breakdown
    total_params = sum(p.numel() for p in model.parameters())
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    feat_params = sum(p.numel() for p in model.feature_cascades.parameters())
    img_params = sum(p.numel() for p in model.image_cascades.parameters())

    print(f"\n  Parameter breakdown:")
    print(f"    Encoder:           {enc_params:>10,}")
    print(f"    Feature cascades:  {feat_params:>10,}  ({model.feat_cascades_count} cascades)")
    print(f"    Decoder:           {dec_params:>10,}")
    print(f"    Image cascades:    {img_params:>10,}  ({len(model.image_cascades)} cascades)")
    print(f"    Total:             {total_params:>10,}")

    # Per-cascade detail
    if len(model.feature_cascades) > 0:
        fc = model.feature_cascades[0]
        unet_p = sum(p.numel() for p in fc.model.parameters())
        proj_p = sum(p.numel() for p in fc.feat_to_img.parameters()) + \
                 sum(p.numel() for p in fc.img_to_feat.parameters())
        print(f"\n  Per feature cascade: UNet={unet_p:,}, DC projections={proj_p:,}, dc_weight=1")
    if len(model.image_cascades) > 0:
        ic = model.image_cascades[0]
        unet_p = sum(p.numel() for p in ic.model.parameters())
        print(f"  Per image cascade:   UNet={unet_p:,}, dc_weight=1")

    print("\n  Cartesian smoke test PASSED")

    # --- Radial test (only if torchkbnufft available) ---
    if TKBN_AVAILABLE:
        print("\n--- Radial FI-VarNet ---")
        n_spokes, n_samples = 200, 400
        model_r = RadialFIVarNet(
            num_cascades=8,
            feat_cascades=4,
            feat_chans=32,
            chans=18,
            pools=2,
            im_size=(400, 200),
            n_spokes=n_spokes,
            n_samples=n_samples,
        ).to(device)

        kspace_r = torch.randn(1, 2, n_spokes, n_samples, device=device)
        spoke_mask = torch.ones(1, n_spokes, device=device)
        spoke_mask[:, ::2] = 0  # 2x undersampling

        out_r = model_r(kspace_r, model_r.default_trajectory, spoke_mask)
        print(f"  Input:  kspace {tuple(kspace_r.shape)}, spoke_mask {tuple(spoke_mask.shape)}")
        print(f"  Output: {tuple(out_r.shape)}")

        total_r = sum(p.numel() for p in model_r.parameters())
        print(f"  Total params: {total_r:,}")
        print("\n  Radial smoke test PASSED")
    else:
        print("\n--- Radial FI-VarNet SKIPPED (torchkbnufft not installed) ---")

    print(f"\n{'=' * 60}")
    print("All smoke tests passed!")
    print(f"{'=' * 60}")
