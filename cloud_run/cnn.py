from typing import Optional, Dict, Any
import torch.nn as nn


class CNN(nn.Module):
    """
    Two-layer CNN:
      x -> Conv2d(1->16, 3x3, p=1) -> ReLU -> Conv2d(16->1, 3x3, p=1) -> ReLU -> (optional Dropout2d)
    - Preserves HxW (no pooling/strides)
    - Dropout controlled by config.model.dropout_enabled / config.model.dropout_p
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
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

        self._dropout_enabled = enabled and p > 0.0
        self._dropout_p = max(0.0, float(p))

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(16, 1, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.drop = (
            nn.Dropout2d(p=self._dropout_p) if self._dropout_enabled else nn.Identity()
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.drop(x)
        return x
