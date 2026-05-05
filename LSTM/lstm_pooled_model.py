"""Bidirectional LSTM + masked mean/max temporal pooling (paper LSTM only)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class LSTMClassifierMeanMax(nn.Module):
    """BiLSTM over packed sequences; classifier input = concat(time-mean, time-max) over valid steps."""

    def __init__(self, input_dim: int, hidden: int, num_layers: int = 1):
        super().__init__()
        self.hidden = hidden
        self.lstm = nn.LSTM(
            input_dim,
            hidden,
            num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden * 4, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(
            x,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        b, t, h2 = out.shape
        dev = out.device
        lens = lengths.to(dev).clamp(min=1)
        idx = torch.arange(t, device=dev).unsqueeze(0).expand(b, -1)
        mask = idx < lens.unsqueeze(1)
        mask_f = mask.unsqueeze(-1).to(dtype=out.dtype)
        denom = lens.to(dtype=out.dtype).unsqueeze(-1)
        mean_pool = (out * mask_f).sum(dim=1) / denom
        neg_large = torch.finfo(out.dtype).min / 2
        masked = out.masked_fill(~mask.unsqueeze(-1), neg_large)
        max_pool = masked.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.fc(pooled).squeeze(-1)
