"""
EfficientNet1D for ECG Emotion Recognition
1D adaptation: MBConv (Inverted Bottleneck) + SE Attention + Depthwise Conv
"""

import torch
import torch.nn as nn


class SE1D(nn.Module):
    """Squeeze-and-Excitation for 1D signals"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.pool(x).squeeze(-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


class MBConv1D(nn.Module):
    """Mobile Inverted Bottleneck Conv 1D with SE"""
    def __init__(self, in_ch, out_ch, expand=4, kernel_size=3, stride=1):
        super().__init__()
        mid_ch = in_ch * expand
        self.use_residual = (stride == 1 and in_ch == out_ch)

        layers = []
        if expand != 1:
            layers += [
                nn.Conv1d(in_ch, mid_ch, 1, bias=False),
                nn.BatchNorm1d(mid_ch),
                nn.SiLU(),
            ]
        layers += [
            nn.Conv1d(mid_ch, mid_ch, kernel_size, stride=stride,
                      padding=kernel_size // 2, groups=mid_ch, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.SiLU(),
        ]
        self.conv = nn.Sequential(*layers)
        self.se = SE1D(mid_ch)
        self.project = nn.Sequential(
            nn.Conv1d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm1d(out_ch),
        )

    def forward(self, x):
        out = self.conv(x)
        out = self.se(out)
        out = self.project(out)
        if self.use_residual:
            out = out + x
        return out


class EfficientNet1D(nn.Module):
    """
    Input: (B, 1, 2560)
    Output: (B, num_classes)
    """
    def __init__(self, num_classes=3, dropout=0.2):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )  # -> 1280

        self.blocks = nn.Sequential(
            MBConv1D(32,  32,  expand=1, kernel_size=3, stride=2),  # ->640
            MBConv1D(32,  48,  expand=4, kernel_size=3, stride=2),  # ->320
            MBConv1D(48,  48,  expand=4, kernel_size=3, stride=1),  # ->320
            MBConv1D(48,  64,  expand=4, kernel_size=5, stride=2),  # ->160
            MBConv1D(64,  64,  expand=4, kernel_size=5, stride=1),  # ->160
            MBConv1D(64,  96,  expand=4, kernel_size=5, stride=2),  # ->80
            MBConv1D(96,  96,  expand=4, kernel_size=5, stride=1),  # ->80
            MBConv1D(96, 128,  expand=4, kernel_size=3, stride=2),  # ->40
        )

        self.head = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


if __name__ == "__main__":
    model = EfficientNet1D(num_classes=3)
    dummy = torch.randn(4, 1, 2560)
    out = model(dummy)
    print("output shape:", out.shape)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {total:.2f}M")

from . import register  # noqa: E402
register("effnet")(EfficientNet1D)
