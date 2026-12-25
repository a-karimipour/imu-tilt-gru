"""A small recurrent network that estimates the up direction.

mode "gru":        input = accelerometer + gyroscope; the network does everything.
mode "filter+gru": the input also has the complementary filter output, and the network
                   only learns a correction that is added to it.
mode "vqf+gru":    the same, but with the stronger VQF filter.
"""
import torch
from torch import nn

G = 9.81          # accelerometer scale
GYR_SCALE = 3.0   # rad/s, rough size of the angular rates
MODES = ("gru", "filter+gru", "vqf+gru")


class TiltGRU(nn.Module):
    def __init__(self, mode="gru", hidden=64):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.corrects_filter = mode != "gru"
        self.gru = nn.GRU(9 if self.corrects_filter else 6, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 3)
        if self.corrects_filter:
            # start with a zero correction, so training starts from the filter
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, acc, gyr, filt):
        """All inputs and the output have the shape (batch, time, 3)."""
        x = [acc / G, gyr / GYR_SCALE]
        if self.corrects_filter:
            x.append(filt)
        h, _ = self.gru(torch.cat(x, dim=-1))   # runs forward in time only (causal)
        y = self.out(h)
        if self.corrects_filter:
            y = filt + y
        return nn.functional.normalize(y, dim=-1)
