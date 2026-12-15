"""
ECA modules for inserting into an ALREADY-PRUNED YOLOv8n.
Located at src/eca_modules.py. Keep src/ on sys.path (handled automatically by the
scripts in this repo) so saved pruned+ECA checkpoints can unpickle these classes.
"""
import math

import torch.nn as nn


class ECA_Identity(nn.Module):
    """Efficient Channel Attention with identity initialisation.

    out = x * 2 * sigmoid(conv1d(avgpool(x)))
    conv1d weights start at zero -> sigmoid(0) = 0.5 -> multiplier = 1.0,
    so right after insertion the network behaves exactly like the pruned model.
    Kernel size is chosen adaptively from the channel count (Wang et al., 2020).
    """

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        nn.init.zeros_(self.conv.weight)

    def forward(self, x):
        y = self.pool(x).squeeze(-1).transpose(-1, -2)      # [B, 1, C]
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)    # [B, C, 1, 1]
        return x * 2.0 * self.sigmoid(y)


class C2f_ECA_Wrapper(nn.Module):
    """Runs an existing (pruned) C2f block, then ECA on its output."""

    def __init__(self, c2f):
        super().__init__()
        self.c2f = c2f
        self.eca = ECA_Identity(c2f.cv2.conv.out_channels)  # works with pruned channel counts
        # Ultralytics routing attributes - forward pass breaks without these
        for attr in ("i", "f", "type", "np"):
            if hasattr(c2f, attr):
                setattr(self, attr, getattr(c2f, attr))

    def forward(self, x):
        return self.eca(self.c2f(x))


def insert_eca(net):
    """Wrap every C2f in net.model with C2f_ECA_Wrapper. Returns number of blocks wrapped."""
    from ultralytics.nn.modules import C2f

    n = 0
    for idx, layer in enumerate(net.model):
        if isinstance(layer, C2f):
            net.model[idx] = C2f_ECA_Wrapper(layer)
            n += 1
    return n
