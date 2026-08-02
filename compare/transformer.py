"""
Transformer for ECG Emotion Recognition
Patch-based 1D Transformer with CLS token
"""

import torch
import torch.nn as nn


class ECGTransformer(nn.Module):
    """
    Input: (B, 1, 2560)
    Output: (B, num_classes)

    2560 samples -> 64 patches (patch_size=40) -> Transformer Encoder -> CLS -> FC
    """
    def __init__(self, num_classes=3, patch_size=40, embed_dim=128,
                 num_heads=4, num_layers=4, ff_dim=256, dropout=0.2):
        super().__init__()
        num_patches = 2560 // patch_size  # 64

        # Patch embedding
        self.patch_embed = nn.Conv1d(1, embed_dim, kernel_size=patch_size,
                                     stride=patch_size)

        # CLS token + positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop  = nn.Dropout(dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation='gelu', batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                              num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Init
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x).transpose(1, 2)          # (B, 64, 128)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)                    # (B, 65, 128)
        x = self.pos_drop(x + self.pos_embed)

        x = self.encoder(x)
        x = self.norm(x[:, 0])                             # CLS token
        return self.classifier(x)


if __name__ == "__main__":
    model = ECGTransformer(num_classes=3)
    dummy = torch.randn(4, 1, 2560)
    out = model(dummy)
    print("output shape:", out.shape)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {total:.2f}M")

from . import register  # noqa: E402
register("transformer")(ECGTransformer)
