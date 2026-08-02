"""
Guo 2025 model reproduction: ResNet + SENet + DWConv
Input: (batch, 1, 2560)
Output: (batch, num_classes)
"""

import torch
import torch.nn as nn


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(torch.nn.functional.softplus(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: per-channel attention"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze  = nn.AdaptiveAvgPool1d(1)
        self.excite   = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 1)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 1), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, L)
        s = self.squeeze(x).squeeze(-1)   # (B, C)
        s = self.excite(s).unsqueeze(-1)  # (B, C, 1)
        return x * s


class DWConvBlock(nn.Module):
    """Depthwise Separable Convolution + BN + Mish"""
    def __init__(self, channels, kernel_size, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.dw = nn.Conv1d(channels, channels, kernel_size,
                            padding=padding, groups=channels, bias=False)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.act = Mish()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class ResBlock(nn.Module):
    """
    Residual block: DWConv(7) + DWConv(5) + DWConv(3) + SENet
    1x1 conv on the skip connection when channels change; stride=2 downsampling.
    """
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        self.expand = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm1d(out_ch)
        )
        self.conv_in = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm1d(out_ch),
            Mish()
        )
        self.dw7  = DWConvBlock(out_ch, 7)
        self.dw5  = DWConvBlock(out_ch, 5)
        self.dw3  = DWConvBlock(out_ch, 3)
        self.se   = SEBlock(out_ch)
        self.act  = Mish()

    def forward(self, x):
        skip = self.expand(x)
        out  = self.conv_in(x)
        out  = self.dw7(out)
        out  = self.dw5(out)
        out  = self.dw3(out)
        out  = self.se(out)
        return self.act(out + skip)


class GUO2025(nn.Module):
    """
    Guo 2025: ResNet + SENet + DWConv
    Input: (B, 1, 2560)
    """
    def __init__(self, num_classes=3):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            Mish()
        )
        self.block1 = ResBlock(32,  64,  stride=2)
        self.block2 = ResBlock(64,  128, stride=2)
        self.block3 = ResBlock(128, 256, stride=2)

        self.gap        = nn.AdaptiveAvgPool1d(1)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            Mish(),
            nn.Dropout(0.3)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.input_layer(x)   # (B, 32, 1280)
        x = self.block1(x)        # (B, 64,  640)
        x = self.block2(x)        # (B, 128, 320)
        x = self.block3(x)        # (B, 256, 160)
        x = self.gap(x)           # (B, 256, 1)
        x = self.projection(x)    # (B, 512)
        return self.classifier(x) # (B, num_classes)


if __name__ == "__main__":
    model = GUO2025(num_classes=3)
    dummy = torch.randn(4, 1, 2560)
    out   = model(dummy)
    print("output shape:", out.shape)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {total:.2f}M  (paper: ~0.54M)")

from . import register  # noqa: E402
register("guo")(GUO2025)
