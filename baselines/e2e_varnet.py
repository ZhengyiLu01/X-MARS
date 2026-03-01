"""
E2E-VarNet for single-coil MRI reconstruction (Cartesian and Radial).

Gradient-step data consistency.
No sensitivity maps (single-coil adaptation).

Cartesian: FFT-based gradient-step DC.
Radial: NUFFT-based gradient-step DC (requires torchkbnufft).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchkbnufft as tkbn
    TKBN_AVAILABLE = True
except ImportError:
    TKBN_AVAILABLE = False


# =============================================================================
# Utility Functions
# =============================================================================

def complex_to_chan(x: torch.Tensor) -> torch.Tensor:
    """(B, H, W) complex → (B, 2, H, W) float."""
    return torch.stack([x.real, x.imag], dim=1)


def chan_to_complex(x: torch.Tensor) -> torch.Tensor:
    """(B, 2, H, W) float → (B, H, W) complex."""
    return torch.complex(x[:, 0], x[:, 1])


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered 2D FFT."""
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1))),
        dim=(-2, -1)
    )


def ifft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered 2D IFFT."""
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1))),
        dim=(-2, -1)
    )


# =============================================================================
# U-Net Components (standard)
# =============================================================================

class ConvBlock(nn.Module):
    """Two-layer convolution block: Conv → InstanceNorm → LeakyReLU → Dropout × 2."""

    def __init__(self, in_chans: int, out_chans: int, drop_prob: float = 0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(out_chans, out_chans, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(drop_prob),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransposeConvBlock(nn.Module):
    """Upsampling block: ConvTranspose2d → InstanceNorm → LeakyReLU."""

    def __init__(self, in_chans: int, out_chans: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(in_chans, out_chans, 2, stride=2, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Unet(nn.Module):
    """U-Net architecture for VarNet cascades."""

    def __init__(
        self,
        in_chans: int = 2,
        out_chans: int = 2,
        chans: int = 18,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
    ):
        super().__init__()

        # Encoder
        self.down_sample_layers = nn.ModuleList([ConvBlock(in_chans, chans, drop_prob)])
        ch = chans
        for _ in range(num_pool_layers - 1):
            self.down_sample_layers.append(ConvBlock(ch, ch * 2, drop_prob))
            ch *= 2

        # Bottleneck
        self.conv = ConvBlock(ch, ch * 2, drop_prob)
        ch *= 2

        # Decoder
        self.up_transpose_conv = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        for _ in range(num_pool_layers):
            self.up_transpose_conv.append(TransposeConvBlock(ch, ch // 2))
            self.up_conv.append(ConvBlock(ch, ch // 2, drop_prob))
            ch //= 2

        # Final 1x1 projection — zero-init so cascades start as identity
        self.final_conv = nn.Conv2d(ch, out_chans, 1)
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stack = []

        # Encoder path
        for layer in self.down_sample_layers:
            x = layer(x)
            stack.append(x)
            x = F.avg_pool2d(x, 2)

        # Bottleneck
        x = self.conv(x)

        # Decoder path with skip connections
        for transpose_conv, conv in zip(self.up_transpose_conv, self.up_conv):
            x = transpose_conv(x)
            skip = stack.pop()
            # Handle size mismatch from odd spatial dimensions
            padding = [0, 0, 0, 0]
            if x.shape[-1] != skip.shape[-1]:
                padding[1] = skip.shape[-1] - x.shape[-1]
            if x.shape[-2] != skip.shape[-2]:
                padding[3] = skip.shape[-2] - x.shape[-2]
            if any(p > 0 for p in padding):
                x = F.pad(x, padding, mode='reflect')
            x = torch.cat([x, skip], dim=1)
            x = conv(x)

        return self.final_conv(x)


# =============================================================================
# NormUnet (instance-normalized U-Net wrapper)
# =============================================================================

class NormUnet(nn.Module):
    """U-Net with input instance normalization, standard NormUnet."""

    def __init__(
        self,
        chans: int = 18,
        num_pools: int = 4,
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        self.num_pools = num_pools
        self.unet = Unet(in_chans, out_chans, chans, num_pools, drop_prob)

    def norm(self, x: torch.Tensor):
        """Instance normalization: normalize real and imag channels separately."""
        b, c, h, w = x.shape
        x_flat = x.view(b, 2, c // 2 * h * w)
        mean = x_flat.mean(dim=2).view(b, 2, 1, 1)
        std = x_flat.std(dim=2).view(b, 2, 1, 1)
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
# VarNet Cascade Block
# =============================================================================

class VarNetBlock(nn.Module):
    """Single VarNet cascade: gradient-step DC + NormUnet refinement.

    Update rule (standard gradient-step):
        k_out = k_current - dc_weight * mask * (k_current - k_ref) - FFT(UNet(IFFT(k_current)))
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))

    def forward(
        self,
        current_kspace: torch.Tensor,
        ref_kspace: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            current_kspace: (B, H, W) complex — running k-space estimate
            ref_kspace: (B, H, W) complex — measured (zero-filled) k-space
            mask: (B, H, W) bool — acquisition mask (True=acquired)

        Returns:
            (B, H, W) complex — updated k-space estimate
        """
        # Soft DC: gradient step on acquired lines
        zero = torch.zeros(1, 1, 1, device=current_kspace.device, dtype=current_kspace.dtype)
        soft_dc = torch.where(mask, current_kspace - ref_kspace, zero) * self.dc_weight

        # CNN regularization: k → image → UNet → image → k
        image = ifft2c(current_kspace)
        image_2ch = complex_to_chan(image)       # (B, 2, H, W)
        correction = self.model(image_2ch)       # (B, 2, H, W)
        model_term = fft2c(chan_to_complex(correction))  # (B, H, W) complex

        return current_kspace - soft_dc - model_term


# =============================================================================
# Full VarNet
# =============================================================================

class E2EVarNet(nn.Module):
    """End-to-End Variational Network for single-coil Cartesian MRI.

    Single-coil End-to-End Variational Network. Gradient-step DC with learnable
    dc_weight (init=1.0) per cascade. No sensitivity maps (single-coil).

    Args:
        num_cascades: Number of unrolled cascades (original: 12).
        chans: U-Net base channels (original: 18).
        pools: U-Net pooling layers / depth (original: 4).
        drop_prob: Dropout probability.
    """

    def __init__(
        self,
        num_cascades: int = 12,
        chans: int = 18,
        pools: int = 4,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        self.cascades = nn.ModuleList([
            VarNetBlock(NormUnet(chans, pools, drop_prob=drop_prob))
            for _ in range(num_cascades)
        ])

    def forward(
        self,
        kspace: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            kspace: Full k-space data (B, 2, H, W) — real/imag channels.
                    Will be masked internally using the acquisition mask.
            mask: Acquisition mask (B, W) — binary, 1=acquired, 0=not.

        Returns:
            Reconstructed image (B, 2, H, W) — real/imag channels.
        """
        # Convert to complex and apply mask
        y_c = chan_to_complex(kspace)              # (B, H, W) complex
        M = mask.unsqueeze(1).expand_as(y_c)       # (B, H, W)
        ref_kspace = y_c * M                       # zero-filled measured k-space

        # Bool mask for DC (broadcast along readout)
        mask_bool = M.bool()

        # Initialize with measured k-space
        kspace_pred = ref_kspace.clone()

        # Apply cascades
        for cascade in self.cascades:
            kspace_pred = cascade(kspace_pred, ref_kspace, mask_bool)

        # IFFT to image domain
        image = ifft2c(kspace_pred)
        return complex_to_chan(image)  # (B, 2, H, W)


# =============================================================================
# Radial VarNet Block (NUFFT-based gradient-step DC)
# =============================================================================

class RadialVarNetBlock(nn.Module):
    """Single radial VarNet cascade: NUFFT gradient-step DC + NormUnet.

    Update rule (image-space, radial adaptation):
        x_out = x_current - dc_weight * A^H D (A x_current - y_ref) / op_norm - UNet(x_current)

    where A = NUFFT forward, A^H = NUFFT adjoint, D = density compensation.
    """

    def __init__(self, model: nn.Module, im_size: tuple):
        super().__init__()
        if not TKBN_AVAILABLE:
            raise ImportError("torchkbnufft required for RadialVarNetBlock")
        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))
        self.im_size = im_size
        self._nufft = None
        self._adjnufft = None

    def _setup_nufft(self, device: torch.device):
        if self._nufft is None:
            self._nufft = tkbn.KbNufft(im_size=self.im_size).to(device)
            self._adjnufft = tkbn.KbNufftAdjoint(im_size=self.im_size).to(device)

    def forward(
        self,
        x_current: torch.Tensor,
        kspace_ref: torch.Tensor,
        trajectory: torch.Tensor,
        dcomp: torch.Tensor,
        op_norm: float,
    ) -> torch.Tensor:
        """
        Args:
            x_current: (B, 2, H, W) current image estimate (real/imag)
            kspace_ref: (B, 1, N) acquired k-space (complex)
            trajectory: (2, N) trajectory points
            dcomp: (1, 1, N) density compensation
            op_norm: ||A^H D A|| normalization factor

        Returns:
            (B, 2, H, W) updated image estimate
        """
        self._setup_nufft(x_current.device)

        # Image to complex
        x_c = chan_to_complex(x_current)  # (B, H, W)
        x_4d = x_c.unsqueeze(1)  # (B, 1, H, W)

        # DC gradient step: A^H D (Ax - y) / op_norm
        pred_k = self._nufft(x_4d, trajectory)  # (B, 1, N)
        residual = (pred_k - kspace_ref) * dcomp
        grad = self._adjnufft(residual, trajectory).squeeze(1)  # (B, H, W)
        grad = grad / max(op_norm, 1e-6)

        dc_term = complex_to_chan(self.dc_weight * grad)  # (B, 2, H, W)

        # CNN regularization
        correction = self.model(x_current)  # (B, 2, H, W)

        return x_current - dc_term - correction


# =============================================================================
# Radial E2E-VarNet
# =============================================================================

class RadialE2EVarNet(nn.Module):
    """End-to-End Variational Network for single-coil radial MRI.

    NUFFT-based gradient-step DC. No sensitivity maps, no weight map,
    no implant mask — vanilla baseline for fair comparison.

    Args:
        num_cascades: Number of unrolled cascades.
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
        chans: int = 18,
        pools: int = 2,
        im_size: tuple = (400, 200),
        n_spokes: int = 200,
        n_samples: int = 400,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        if not TKBN_AVAILABLE:
            raise ImportError("torchkbnufft required for RadialE2EVarNet")

        self.im_size = im_size
        self.n_spokes = n_spokes
        self.n_samples = n_samples

        self.cascades = nn.ModuleList([
            RadialVarNetBlock(
                NormUnet(chans, pools, drop_prob=drop_prob),
                im_size=im_size,
            )
            for _ in range(num_cascades)
        ])

        # Default trajectory (placeholder — call set_data_trajectory with real data)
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
        kspace_c = torch.complex(kspace_data[:, 0], kspace_data[:, 1])  # (B, n_spokes, n_samples)
        acquired_idx = torch.where(spoke_mask[0] > 0.5)[0]

        acquired_kspace = kspace_c[:, acquired_idx, :]
        acquired_kspace_flat = acquired_kspace.reshape(B, 1, -1)  # (B, 1, N)

        # Acquired trajectory
        traj_full = trajectory.to(device)
        traj_reshaped = traj_full.reshape(2, self.n_spokes, self.n_samples)
        traj_acquired = traj_reshaped[:, acquired_idx, :].reshape(2, -1)

        # Density compensation (cached for full trajectory, sub-selected per call)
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

        # Operator norm for gradient normalization
        adjnufft = tkbn.KbNufftAdjoint(im_size=self.im_size).to(device)
        nufft = tkbn.KbNufft(im_size=self.im_size).to(device)
        with torch.no_grad():
            probe = torch.randn(1, 1, *self.im_size, dtype=torch.complex64, device=device)
            Ap = nufft(probe, traj_acquired)
            ADAp = adjnufft(Ap * dcomp, traj_acquired)
            op_norm = (ADAp.norm() / probe.norm()).item()

        # Initial estimate: density-compensated NUFFT adjoint
        x_init = adjnufft(acquired_kspace_flat * dcomp, traj_acquired)  # (B, 1, H, W)
        x = complex_to_chan(x_init.squeeze(1))  # (B, 2, H, W)

        # Cascade refinement
        for cascade in self.cascades:
            x = cascade(x, acquired_kspace_flat, traj_acquired, dcomp, op_norm)

        return x
