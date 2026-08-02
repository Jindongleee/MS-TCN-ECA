"""
MS-TCN-ECA-SD
(Multi-Scale TCN + Efficient Channel Attention + Stochastic Depth)

Ablation-ready architecture:
  - branch_chs : split ablation (None -> even split, e.g. 64ch -> [21, 21, 22])
  - dilations  : block/dilation-schedule ablation
                 (None -> [1,2,4,8,16,32], i.e. 6 blocks, power-of-2 growth)
  - use_eca    : components ablation (False removes ECA)
  - use_sd     : components ablation (False disables Stochastic Depth, drop_path_rate=0)
  - eca_k      : ECA kernel size ablation (default 5)

Architecture:
  Input (1x2560)
  -> input channel projection (1 -> 64)
  -> MS_TCN_ECA_Block x N (dilation = 1,2,4,8,16,32)
     each block: 3x parallel dilated conv (k=3,5,7) -> concat -> BN -> GELU
                 -> 3x parallel dilated conv (k=3,5,7) -> concat -> BN
                 -> ECA -> Stochastic Depth -> + residual -> GELU
  -> GAP -> FC(64 -> 256 -> 3)

Parameters: ~0.27M (default config)
"""

import torch
import torch.nn as nn


# -- ECA (Efficient Channel Attention) --------------------------------------

class ECA(nn.Module):
    """
    Efficient Channel Attention (Wang et al., CVPR 2020)
    Channel-wise 1D conv only -> parameters: k_size
    """
    def __init__(self, channels, k_size=5):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size,
                              padding=k_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).unsqueeze(1)
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.squeeze(1).unsqueeze(-1)
        return x * y.expand_as(x)


# -- Stochastic Depth --------------------------------------------------------

def drop_path(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = torch.bernoulli(
        torch.full(shape, keep_prob, device=x.device, dtype=x.dtype)
    )
    return x * mask / keep_prob


# -- Multi-Scale TCN + ECA Block --------------------------------------------

class MSTCNECABlock(nn.Module):
    """
    Multi-Scale Dilated Block + ECA + Stochastic Depth

    branch_chs:
      - None  : default even split [n_ch // n_branches] * n_branches,
                remainder added to the last branch
                (e.g. n_ch=64, kernels=(3,5,7) -> [21, 21, 22])
      - list  : explicit split. len == len(kernels), sum == n_ch required.
    use_eca:
      - True  : apply ECA (default)
      - False : remove ECA (Identity) -- components ablation
    eca_k: ECA kernel size (default 5) -- ECA kernel ablation
    """
    def __init__(self, n_ch, kernels=(3, 5, 7), dilation=1,
                 dropout=0.2, drop_path_rate=0.0, branch_chs=None,
                 use_eca=True, eca_k=5):
        super().__init__()
        n_branches = len(kernels)

        if branch_chs is None:
            branch_chs = [n_ch // n_branches] * n_branches
            branch_chs[-1] += n_ch % n_branches
        else:
            branch_chs = list(branch_chs)
            assert len(branch_chs) == n_branches, \
                f"branch_chs len({len(branch_chs)}) != kernels len({n_branches})"
            assert sum(branch_chs) == n_ch, \
                f"sum(branch_chs)={sum(branch_chs)} != n_ch={n_ch}"

        self.branch_chs = branch_chs

        # Conv layer 1: multi-scale
        self.conv1_branches = nn.ModuleList()
        for k, bc in zip(kernels, branch_chs):
            pad = dilation * (k - 1) // 2
            self.conv1_branches.append(
                nn.Conv1d(n_ch, bc, k, padding=pad,
                          dilation=dilation, bias=False)
            )
        self.bn1  = nn.BatchNorm1d(n_ch)
        self.act1 = nn.Sequential(nn.GELU(), nn.Dropout(dropout))

        # Conv layer 2: multi-scale
        self.conv2_branches = nn.ModuleList()
        for k, bc in zip(kernels, branch_chs):
            pad = dilation * (k - 1) // 2
            self.conv2_branches.append(
                nn.Conv1d(n_ch, bc, k, padding=pad,
                          dilation=dilation, bias=False)
            )
        self.bn2 = nn.BatchNorm1d(n_ch)

        # ECA (toggle, variable kernel size) + activation
        self.eca  = ECA(n_ch, k_size=eca_k) if use_eca else nn.Identity()
        self.act2 = nn.GELU()
        self.drop_path_rate = drop_path_rate

    def forward(self, x):
        out = torch.cat([b(x) for b in self.conv1_branches], dim=1)
        out = self.act1(self.bn1(out))
        out = torch.cat([b(out) for b in self.conv2_branches], dim=1)
        out = self.bn2(out)
        out = self.eca(out)
        out = drop_path(out, self.drop_path_rate, self.training)
        return self.act2(out + x)


# -- MS-TCN-ECA-SD Model -----------------------------------------------------

class TCN(nn.Module):
    """
    MS-TCN-ECA-SD for ECG Emotion Recognition
    Input: (B, 1, 2560)
    Output: (B, num_classes)

    Ablation params:
      branch_chs : split (None -> 21-21-22)
      dilations  : blocks/dilation (None -> [1,2,4,8,16,32]). n_blocks = len(dilations)
      use_eca    : ECA on/off (components)
      use_sd     : Stochastic Depth on/off (components). False ignores drop_path_rate (=0)
      eca_k      : ECA kernel size (default 5)
    """
    def __init__(self, num_classes=3, n_ch=64, kernels=(3, 5, 7),
                 dropout=0.2, drop_path_rate=0.1, branch_chs=None,
                 dilations=None, use_eca=True, use_sd=True, eca_k=5):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Conv1d(1, n_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(n_ch),
            nn.GELU(),
        )

        if dilations is None:
            dilations = [1, 2, 4, 8, 16, 32]
        n_blocks = len(dilations)

        # Stochastic Depth toggle: 0 when disabled
        eff_dpr = drop_path_rate if use_sd else 0.0
        dpr = [eff_dpr * i / max(n_blocks - 1, 1)
               for i in range(n_blocks)]

        self.blocks = nn.Sequential(*[
            MSTCNECABlock(n_ch, kernels, d, dropout, dp, branch_chs,
                          use_eca=use_eca, eca_k=eca_k)
            for d, dp in zip(dilations, dpr)
        ])

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_ch, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.blocks(x)
        x = self.gap(x)
        return self.classifier(x)


def make_dilations(n_blocks):
    """n_blocks -> power-of-2 dilation list. e.g. 4 -> [1,2,4,8], 6 -> [1,2,4,8,16,32]"""
    return [2 ** i for i in range(n_blocks)]


if __name__ == "__main__":
    dummy = torch.randn(4, 1, 2560)

    print("=== dilation ablation (6 blocks fixed) ===")
    for name, dil in [("pow2 (default)", [1,2,4,8,16,32]),
                      ("linear",     [1,2,3,4,5,6]),
                      ("pow3",       [1,3,9,27,81,243])]:
        model = TCN(num_classes=3, dilations=dil)
        out = model(dummy)
        total = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{name} {dil}: out={tuple(out.shape)}, params={total:.4f}M")

    print("=== ECA kernel ablation ===")
    for k in [3, 5, 7]:
        model = TCN(num_classes=3, eca_k=k)
        out = model(dummy)
        total = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"eca_k={k}: out={tuple(out.shape)}, params={total:.4f}M")
