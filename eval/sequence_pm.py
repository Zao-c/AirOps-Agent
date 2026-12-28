"""Six-hour forecasts from 24 consecutive PM2.5 observations. No trained artifacts in git."""

from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

WINDOW = 24
HORIZON = 6
BATCH = 1024

_BaseModule = nn.Module if nn is not None else object


class SequenceForecast(_BaseModule):
    """Learn change from the last reading, in units of 100 micrograms/m³."""

    def __init__(self, family):
        if torch is None or nn is None:
            raise ModuleNotFoundError("PyTorch is required for SequenceForecast")
        super().__init__()
        self.family = family
        width = 16
        if family == "lstm":
            self.encoder = nn.LSTM(1, width, batch_first=True)
        elif family == "transformer":
            # Six ordered four-hour tokens keep the CPU experiment small.
            self.patch = nn.Linear(4, width)
            self.position = nn.Parameter(torch.randn(1, WINDOW // 4, width) * 0.1)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(width, 2, 32, dropout=0.0, batch_first=True),
                num_layers=1,
                enable_nested_tensor=False,
            )
        else:
            raise ValueError(f"Unsupported model {family}")
        self.head = nn.Linear(width, 1)

    def forward(self, raw):
        x = raw / 100.0
        if self.family == "lstm":
            features, _ = self.encoder(x.unsqueeze(-1))
        else:
            tokens = self.patch(x.reshape(len(x), WINDOW // 4, 4)) + self.position
            features = self.encoder(tokens)
        return raw[:, -1] + 100.0 * self.head(features[:, -1]).squeeze(-1)


def load_model(path):
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for load_model")
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = SequenceForecast(state["family"])
    model.load_state_dict(state["weights"])
    return model.eval()


def predict(model, x):
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for predict")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != WINDOW or not np.isfinite(x).all():
        raise ValueError("Expected finite (n, 24) oldest-to-latest hourly PM2.5")
    if not len(x):
        return np.empty(0, dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        return (
            torch.cat([model(batch) for batch in torch.tensor(x).split(BATCH)])
            .clamp_min(0)
            .numpy()
        )


def fit(family, x, target, epochs=4):
    if torch is None or nn is None:
        raise ModuleNotFoundError("PyTorch is required for fit")
    torch.manual_seed(2026)
    model = SequenceForecast(family)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.SmoothL1Loss(beta=5.0)
    data = torch.tensor(x, dtype=torch.float32)
    labels = torch.tensor(target, dtype=torch.float32)
    for epoch in range(epochs):
        total = 0.0
        for ids in torch.randperm(len(labels)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(data[ids]), labels[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(ids)
        print(
            f"{family} epoch {epoch + 1} train loss {total / len(labels):.3f}",
            flush=True,
        )
    return model.eval()
