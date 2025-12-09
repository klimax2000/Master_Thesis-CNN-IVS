from _paths import ROOT, OUTPUT_DIR, RESULTS_DIR, LOGS_DIR, CKPT_DIR, resolve_rel
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any


class CNN2(nn.Module):
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        dropout_enabled: Optional[bool] = None,
        dropout_p: Optional[float] = None,
    ):
        super().__init__()

        # Resolve dropout settings (defaults -> config -> explicit args)
        enabled, p = False, 0.10
        if isinstance(config, dict):
            m = config.get("model", {})
            enabled = bool(m.get("dropout_enabled", enabled))
            p = float(m.get("dropout_p", p))
        if dropout_enabled is not None:
            enabled = bool(dropout_enabled)
        if dropout_p is not None:
            p = float(dropout_p)

        self._dropout_enabled = enabled
        self._dropout_p = p

        def _drop():
            return (
                nn.Dropout2d(p=self._dropout_p)
                if self._dropout_enabled and self._dropout_p > 0
                else nn.Identity()
            )

        # Encoder (Downsampling)
        # First level: input (N,1,8,11) → (N,8,8,11)
        self.enc1_conv = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            _drop(),
            # nn.BatchNorm2d(8),
        )
        self.enc1_pool = nn.MaxPool2d(2)  # after appending col: 8x12 → 4x6

        # Second level: (N,8,4,6) → (N,16,4,6)
        self.enc2_conv = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            _drop(),
            # nn.BatchNorm2d(16),
        )
        self.enc2_pool = nn.MaxPool2d(2)  # 4x6 → 2x3

        # Bottleneck: (N,16,2,3) → (N,32,2,3)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            _drop(),
            # nn.BatchNorm2d(32),
        )

        # Decoder (Upsampling via transposed convs)
        # Up: 2x3 → 4x6 (no output_padding)
        self.up1 = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)
        # Concat with skip₂ (16ch) → 32+16=48 → 16
        self.dec1_conv = nn.Sequential(
            nn.Conv2d(32 + 16, 16, 3, padding=1),
            nn.ReLU(),
            _drop(),
            # nn.BatchNorm2d(16),
        )

        # Up: 4x6 → 8x12 (no output_padding)
        self.up2 = nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2)
        # After crop to 8x11, concat with skip₁ (8ch) → 16+8=24 → 8
        self.dec2_conv = nn.Sequential(
            nn.Conv2d(16 + 8, 8, 3, padding=1),
            nn.ReLU(),
            _drop(),
            # nn.BatchNorm2d(8),
        )

        # Output layer: (N,8,8,11) → (N,1,8,11)
        self.output_conv = nn.Conv2d(8, 1, 1)

    def append_zero_column(self, x: torch.Tensor) -> torch.Tensor:
        # Pad right side of width dimension by 1 with zeros: (left, right, top, bottom)
        return F.pad(x, (0, 1, 0, 0), value=0.0)

    def crop_right(self, x: torch.Tensor, target_w: int = 11) -> torch.Tensor:
        # Crop rightmost columns to reach target width
        w = x.size(-1)
        if w > target_w:
            return x[..., :target_w]
        return x

    def forward(self, x):
        # Encoder
        enc1 = self.enc1_conv(x)  # (N,8,8,11) — keep as skip₁ (unpadded)
        skip1 = enc1
        x = self.append_zero_column(enc1)  # (N,8,8,12)
        x = self.enc1_pool(x)  # (N,8,4,6)

        enc2 = self.enc2_conv(x)  # (N,16,4,6) — keep as skip₂
        skip2 = enc2
        x = self.enc2_pool(enc2)  # (N,16,2,3)
        x = self.bottleneck(x)  # (N,32,2,3)

        # Decoder with skip connections
        x = self.up1(x)  # (N,32,4,6)
        x = torch.cat([x, skip2], dim=1)  # (N,48,4,6)
        x = self.dec1_conv(x)  # (N,16,4,6)

        x = self.up2(x)  # (N,16,8,12)
        x = self.crop_right(x, target_w=skip1.shape[-1])  # (N,16,8,11)
        x = torch.cat([x, skip1], dim=1)  # (N,24,8,11)
        x = self.dec2_conv(x)  # (N,8,8,11)

        return self.output_conv(x)  # (N,1,8,11)
