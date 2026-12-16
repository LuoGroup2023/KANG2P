"""Equation-based KANG2P. Each supplied matrix has its own reconstruction path."""

import math
import torch
from torch import nn
import torch.nn.functional as F


def block(n_in, n_out, dropout):
    return nn.Sequential(
        nn.Linear(n_in, n_out), nn.LeakyReLU(0.01), nn.LayerNorm(n_out), nn.Dropout(dropout)
    )


class Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.path = nn.Sequential(
            block(width, width, dropout), nn.Linear(width, width), nn.LayerNorm(width)
        )

    def forward(self, x):
        return x + self.path(x)


class SelfAttention(nn.Module):
    """Attend over hidden groups within each sample, never across samples."""

    def __init__(self, width):
        super().__init__()
        if width % 8:
            raise ValueError("Decoder width must be divisible by eight")
        self.token_width = width // 8
        self.attention = nn.MultiheadAttention(self.token_width, 1, batch_first=True)

    def forward(self, x):
        h = x.reshape(len(x), 8, self.token_width)
        a, _ = self.attention(h, h, h, need_weights=False)
        return x + a.flatten(1)


class FourierKAN(nn.Module):
    def __init__(self, width, outputs, grid_size):
        super().__init__()
        self.register_buffer("k", torch.arange(1, grid_size + 1).float())
        self.coeff = nn.Parameter(
            torch.randn(outputs, width * 2 * grid_size) / math.sqrt(width * grid_size)
        )
        self.bias = nn.Parameter(torch.zeros(outputs))

    def forward(self, x):
        phase = x.float().unsqueeze(-1) * self.k
        basis = torch.cat([phase.sin(), phase.cos()], dim=-1)
        return F.linear(basis.flatten(1), self.coeff, self.bias)


class PaperKAN(nn.Module):
    def __init__(
        self, dimensions, hidden_dim, latent_dim, head_dim, dropout, grid_size, regression=False
    ):
        super().__init__()
        self.names = tuple(dimensions)
        if not self.names or any(w < 1 for w in dimensions.values()):
            raise ValueError("Need nonempty inputs")
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.projections = nn.ModuleDict()
        h, d = hidden_dim, latent_dim
        for m, w in dimensions.items():
            self.encoders[m] = nn.Sequential(block(w, h, dropout), Residual(h, dropout), nn.Linear(h, d))
            self.decoders[m] = nn.Sequential(
                nn.Linear(d, h),
                nn.LeakyReLU(0.01),
                nn.LayerNorm(h),
                SelfAttention(h),
                Residual(h, dropout),
                nn.Linear(h, w),
            )
            self.projections[m] = nn.Linear(d, d)
        size = len(self.names) * d
        self.gate = nn.Linear(size, size) if len(self.names) > 1 else None
        self.head = nn.Sequential(
            FourierKAN(d, head_dim, grid_size),
            nn.LeakyReLU(0.01),
            nn.LayerNorm(head_dim),
            nn.Dropout(dropout),
            FourierKAN(head_dim, 1, grid_size),
        )

        if regression:
            # The training target is min-max scaled. Start at its range midpoint.
            # The largest angular frequency is one radian per input unit.
            with torch.no_grad():
                self.head[-1].coeff.zero_()
                self.head[-1].bias.fill_(0.5)
                for layer in (self.head[0], self.head[-1]):
                    layer.k.div_(grid_size)

    def fuse(self, latent):
        h = torch.stack([self.projections[m](latent[m]) for m in self.names], dim=1)
        if self.gate is None:
            return h[:, 0], torch.ones_like(h)
        scores = self.gate(h.flatten(1)).reshape_as(h)
        weights = scores.float().softmax(dim=1)
        return (weights * h).sum(dim=1), weights

    def forward(self, inputs, reconstruct=True):
        z = {m: self.encoders[m](inputs[m]) for m in self.names}
        fused, weights = self.fuse(z)
        prediction = self.head(fused).flatten().float()
        rec = prediction.new_zeros(())
        if reconstruct:
            rec = torch.stack(
                [F.mse_loss(self.decoders[m](z[m]).float(), inputs[m]) for m in self.names]
            ).mean()
        return prediction, rec, weights
