"""Chapter 2 research models. All inputs are batched by (origin, city)."""

import torch
from torch import nn
import torch.nn.functional as F


class FoldedConv(nn.Module):
    """Per-example FFT periods, zero-padded folded-grid convolution via sparse gathers.

    A flat gather avoids padding every example to the largest period in the batch.
    Offsets are (cycle, within-cycle) and never wrap at the right edge.
    """

    def __init__(self, inception=False, k=2):
        super().__init__()
        self.k = k
        self.inception = inception
        offsets = [(0, 0), (-1, 0), (0, -1), (-2, 0), (0, -2)]
        if inception:
            offsets = [(i, j) for i in range(-1, 2) for j in range(-1, 2)]
            self.point = nn.Linear(1, 8)
        self.register_buffer("offsets", torch.tensor(offsets).T.contiguous())
        self.conv = nn.Linear(len(offsets), 8)
        self.reduce = nn.Linear(8, 1)

    def forward(self, x):
        n, length = x.shape
        amp, freq = torch.fft.rfft(x).abs()[:, 1:].topk(self.k)
        period = ((length + freq) // (freq + 1)).unsqueeze(-1)
        t = torch.arange(length, device=x.device)
        row, col = self.offsets
        j = (t % period).unsqueeze(-1) + col
        pos = t[:, None] + period.unsqueeze(-1) * row + col
        valid = (j >= 0) & (j < period.unsqueeze(-1)) & (pos >= 0) & (pos < length)
        grid = x.gather(1, pos.clamp(0, length - 1).flatten(1)).view_as(pos) * valid
        hidden = self.conv(grid)
        if self.inception:
            hidden = (hidden + self.point(x[:, None, :, None])) / 2
        value = self.reduce(F.gelu(hidden)).squeeze(-1)
        return (amp.softmax(1).unsqueeze(-1) * value).sum(1)


def dense(length, width, out):
    return nn.Sequential(nn.Linear(length, width), nn.ReLU(), nn.Linear(width, out))


class Trend(nn.Module):
    def __init__(self, look, horizon, order=2):
        super().__init__()
        self.fc = dense(look, look + horizon, 2 * (order + 1))
        for name, size in [("history", look), ("future", horizon)]:
            self.register_buffer(
                name, (torch.arange(size) / size) ** torch.arange(order + 1)[:, None]
            )

    def forward(self, x, cov):
        b, f = self.fc(x).chunk(2, 1)
        return b @ self.history, f @ self.future


class Periodic(nn.Module):
    def __init__(self, look, horizon):
        super().__init__()
        self.conv = FoldedConv()
        self.project = nn.Linear(look, look + horizon)

    def forward(self, x, cov):
        return self.project(self.conv(x)).tensor_split([x.size(1)], dim=1)


class Covariate(nn.Module):
    def __init__(self, look, horizon, q=14):
        super().__init__()
        self.fc = dense(look, look + horizon, 2 * q)
        self.tcn = nn.Sequential(
            nn.ConstantPad1d((2, 0), 0),
            nn.Conv1d(q, q, 3),
            nn.ReLU(),
            nn.ConstantPad1d((4, 0), 0),
            nn.Conv1d(q, q, 3, dilation=2),
        )

    def forward(self, x, cov):
        basis = self.tcn(cov.transpose(1, 2))
        b, f = self.fc(x).chunk(2, 1)
        return (
            (basis[:, :, : x.size(1)] * b[:, :, None]).sum(1),
            (basis[:, :, x.size(1) :] * f[:, :, None]).sum(1),
        )


class STNHA(nn.Module):
    def __init__(self, look, horizon, blocks=1):
        super().__init__()
        # The panel precomputes D^-1/2 (A+I) D^-1/2 X. Signed channels preserve lows.
        self.graph = dense(1, 4, 1)
        self.layers = nn.ModuleList(
            cls(look, horizon)
            for cls in (Trend, Periodic, Covariate)
            for _ in range(blocks)
        )

    def forward(self, x, spatial, cov):
        residual = self.graph(spatial.unsqueeze(-1)).squeeze(-1)
        out = 0
        for block in self.layers:
            back, forecast = block(residual, cov)
            residual = residual - back
            out = out + forecast
        return out


class Recurrent(nn.Module):
    def __init__(self, horizon, graph):
        super().__init__()
        self.graph = graph
        self.encode = dense(1, 4, 4) if graph else nn.Identity()
        self.cell = nn.LSTM(4 if graph else 1, 32, batch_first=True)
        self.head = nn.Linear(32, horizon)

    def forward(self, x, spatial, cov):
        seq = self.encode((spatial if self.graph else x).unsqueeze(-1))
        return self.head(self.cell(seq)[0][:, -1])


class DLinear(nn.Module):
    def __init__(self, look, horizon):
        super().__init__()
        self.trend = nn.Linear(look, horizon)
        self.season = nn.Linear(look, horizon)

    def forward(self, x, spatial, cov):
        smooth = F.avg_pool1d(
            F.pad(x[:, None], (12, 12), mode="replicate"), 25, 1
        ).squeeze(1)
        return self.trend(smooth) + self.season(x - smooth)


class NBeats(nn.Module):
    def __init__(self, look, horizon):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(look, 96),
                nn.ReLU(),
                nn.Linear(96, 96),
                nn.ReLU(),
                nn.Linear(96, look + horizon),
            )
            for _ in range(3)
        )

    def forward(self, x, spatial, cov):
        out = 0
        for block in self.blocks:
            b, f = block(x).tensor_split([x.size(1)], dim=1)
            x = x - b
            out = out + f
        return out


class TimesNet(nn.Module):
    """Compact single TimesBlock with 1x1 and 3x3 branches."""

    def __init__(self, look, horizon):
        super().__init__()
        self.extend = nn.Linear(look, look + horizon)
        self.mix = FoldedConv(inception=True)
        self.horizon = horizon

    def forward(self, x, spatial, cov):
        mean = x.mean(1, keepdim=True)
        scale = (x.var(1, keepdim=True) + 1e-5).sqrt()
        z = self.extend((x - mean) / scale)
        return (z + self.mix(z))[:, -self.horizon :] * scale + mean


MODELS = {
    "ST-NHA": STNHA,
    "N-BEATS": NBeats,
    "DLinear": DLinear,
    "TimesNet": TimesNet,
    "LSTM": lambda look, h: Recurrent(h, False),
    "GC-LSTM": lambda look, h: Recurrent(h, True),
}
