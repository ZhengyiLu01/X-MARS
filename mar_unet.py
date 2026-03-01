"""
Metal Artifact Reduction (MAR) U-Net Model

A U-Net architecture for reducing metal artifacts in MRI reconstructions.
Input: Metal-corrupted reconstruction image
Output: Clean reconstruction image (metal artifacts removed)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Double convolution block: (Conv2d -> Norm -> ReLU) x 2"""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None,
                 norm_type: str = 'bn'):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        def get_norm(channels):
            if norm_type == 'in':
                return nn.InstanceNorm2d(channels, affine=True)
            return nn.BatchNorm2d(channels)

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            get_norm(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            get_norm(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downsampling block: MaxPool -> DoubleConv"""

    def __init__(self, in_channels: int, out_channels: int, norm_type: str = 'bn'):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, norm_type=norm_type)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling block: Upsample -> Concat -> DoubleConv"""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True,
                 norm_type: str = 'bn'):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, norm_type=norm_type)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, norm_type=norm_type)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Handle size mismatch due to pooling
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Output convolution: 1x1 conv to desired output channels"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class MARUNet(nn.Module):
    """
    U-Net for Metal Artifact Reduction.

    Architecture:
    - Encoder: 4 downsampling blocks (64 -> 128 -> 256 -> 512 -> 1024)
    - Decoder: 4 upsampling blocks with skip connections
    - Residual connection from input to output (learns artifact residual)

    Args:
        in_channels: Number of input channels (1 for grayscale MRI)
        out_channels: Number of output channels (1 for grayscale MRI)
        base_features: Base number of features (doubled at each level)
        bilinear: Use bilinear upsampling (True) or transposed conv (False)
        residual: Use residual learning (output = input + network_output)
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_features: int = 64,
        bilinear: bool = True,
        residual: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.residual = residual

        # Encoder
        self.inc = DoubleConv(in_channels, base_features)
        self.down1 = Down(base_features, base_features * 2)
        self.down2 = Down(base_features * 2, base_features * 4)
        self.down3 = Down(base_features * 4, base_features * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_features * 8, base_features * 16 // factor)

        # Decoder
        self.up1 = Up(base_features * 16, base_features * 8 // factor, bilinear)
        self.up2 = Up(base_features * 8, base_features * 4 // factor, bilinear)
        self.up3 = Up(base_features * 4, base_features * 2 // factor, bilinear)
        self.up4 = Up(base_features * 2, base_features, bilinear)
        self.outc = OutConv(base_features, out_channels)

    def forward(self, x, return_residual: bool = False):
        input_x = x

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        residual = self.outc(x)

        # Residual connection: learn the correction/artifact
        if self.residual:
            out = input_x + residual
        else:
            out = residual

        if return_residual:
            return out, residual
        return out


class MARUNetSmall(nn.Module):
    """
    Smaller U-Net variant for faster training/inference.

    Architecture:
    - Encoder: 3 downsampling blocks (32 -> 64 -> 128 -> 256)
    - Decoder: 3 upsampling blocks with skip connections
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_features: int = 32,
        bilinear: bool = True,
        residual: bool = True,
        norm_type: str = 'bn'
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.residual = residual

        # Encoder
        self.inc = DoubleConv(in_channels, base_features, norm_type=norm_type)
        self.down1 = Down(base_features, base_features * 2, norm_type=norm_type)
        self.down2 = Down(base_features * 2, base_features * 4, norm_type=norm_type)
        factor = 2 if bilinear else 1
        self.down3 = Down(base_features * 4, base_features * 8 // factor, norm_type=norm_type)

        # Decoder
        self.up1 = Up(base_features * 8, base_features * 4 // factor, bilinear, norm_type=norm_type)
        self.up2 = Up(base_features * 4, base_features * 2 // factor, bilinear, norm_type=norm_type)
        self.up3 = Up(base_features * 2, base_features, bilinear, norm_type=norm_type)
        self.outc = OutConv(base_features, out_channels)

    def forward(self, x, return_residual: bool = False):
        input_x = x

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Decoder
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        residual = self.outc(x)

        # Residual connection
        if self.residual:
            out = input_x + residual
        else:
            out = residual

        if return_residual:
            return out, residual
        return out


def get_mar_unet(model_type: str = 'standard', **kwargs) -> nn.Module:
    """
    Factory function to get MAR U-Net model.

    Args:
        model_type: 'standard' or 'small'
        **kwargs: Additional arguments passed to model constructor

    Returns:
        MAR U-Net model
    """
    if model_type == 'standard':
        return MARUNet(**kwargs)
    elif model_type in ('small', 'fine_tuned'):
        # 'fine_tuned' uses the same architecture as 'small'
        return MARUNetSmall(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == '__main__':
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test standard model
    model = MARUNet(in_channels=1, out_channels=1, residual=True).to(device)
    x = torch.randn(2, 1, 320, 320).to(device)
    y = model(x)
    print(f"Standard MARUNet:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test small model
    model_small = MARUNetSmall(in_channels=1, out_channels=1, residual=True).to(device)
    y_small = model_small(x)
    print(f"\nSmall MARUNet:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y_small.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model_small.parameters()):,}")
