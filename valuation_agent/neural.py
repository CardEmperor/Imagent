"""A patch transformer that forecasts a stock's return relative to the market, and how uncertain it is.

Input: the last 64 price observations (about a year, mostly weekly) and the features the simpler
models use. Output, for one to six months ahead: the centre and the width of a Student-t distribution.
One network is trained on every stock at once. Training needs PyTorch; forecasting needs only
onnxruntime.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .history import Panel

STEPS, CHANNELS, PATCH = 64, 5, 4
STATICS = 14
SEEDS = (0, 1, 2)
EPOCHS = 6


def inputs(p: Panel, month) -> tuple[np.ndarray, np.ndarray]:
    """(stocks x STEPS x CHANNELS, stocks x STATICS) from prices up to the month's row."""
    first = month.row - STEPS
    if first < 0:
        raise ValueError("not enough history for the neural model")
    rows = slice(first, month.row + 1)
    close, value = p.close[rows][:, month.stocks], p.value[rows][:, month.stocks]
    weeks = np.maximum(np.diff([d.toordinal() for d in p.dates[rows]]) / 7, 1 / 7)[:, None]
    seen = ~np.isnan(close)
    filled = close.copy()
    for i in range(1, len(filled)):
        filled[i] = np.where(seen[i], filled[i], filled[i - 1])
    moves = np.nan_to_num(np.diff(np.log(filled), axis=0)) / weeks**.5
    market = np.diff(np.log(p.index[rows]))[:, None] / weeks**.5
    traded = np.log(np.nan_to_num(value, nan=0) + .01)
    x = np.stack([
        moves / np.maximum(moves.std(0), .005),
        np.broadcast_to(market / max(market.std(), .005), moves.shape),
        (traded - traded.mean(0))[1:] / 2,
        np.broadcast_to(weeks, moves.shape),
        seen[1:].astype(float),
    ], axis=-1)
    raw = month.raw
    s = np.column_stack([month.x, np.log(np.clip(raw[:, 4:6], .05, 3)), raw[:, 7] <= np.log(1.05),
                         np.full(len(raw), np.log(market.std() * 52**.5))])
    return np.clip(x, -6, 6).transpose(1, 0, 2).astype(np.float32), s.astype(np.float32)


def _network(horizons: int, width: int = 48):
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.patches = nn.Linear(PATCH * CHANNELS, width)
            self.position = nn.Parameter(torch.randn(1, STEPS // PATCH, width) * .02)
            self.static = nn.Sequential(nn.Linear(STATICS, width), nn.GELU(), nn.Dropout(.2))
            layer = nn.TransformerEncoderLayer(width, 4, 2 * width, .2, "gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Dropout(.2), nn.Linear(2 * width, 2 * horizons))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, x, s):
            s = self.static(s)
            tokens = self.patches(x.reshape(-1, STEPS // PATCH, PATCH * CHANNELS)) + self.position + s[:, None]
            out = self.head(torch.cat([self.encoder(tokens).mean(1), s], 1))
            return out[:, :horizons], out[:, horizons:]  # centre and log width, both in units of `spread`

    return Network()


def train(data: list[tuple], horizons: int, log=lambda line: None) -> list:
    """One network per seed. `data`: (x, s, target, weight) per month; targets are in units of spread, NaN if unknown."""
    import torch

    x, s, y, w = (torch.from_numpy(np.concatenate([d[i] for d in data]).astype(np.float32)) for i in range(4))
    known = torch.isfinite(y)
    y = torch.nan_to_num(y).clamp(-6, 6)
    networks = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = _network(horizons)
        steps = EPOCHS * (len(x) // 2048 + 1)
        optimiser = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps)
        net.train()
        for _ in range(EPOCHS):
            total = 0.0
            for batch in torch.randperm(len(x)).split(2048):
                centre, width = net(x[batch], s[batch])
                z = torch.distributions.StudentT(5.0, centre, width.clamp(-3, 3).exp())
                loss = -(z.log_prob(y[batch]) * known[batch] * w[batch, None]).sum() / known[batch].sum().clamp(min=1)
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                total += loss.item()
        log(f"  seed {seed}: loss {total / (steps / EPOCHS):.4f}")
        networks.append(net.eval())
    return networks


def predict(networks: list, x: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average centre and width over the seeds, in units of spread."""
    import torch

    with torch.no_grad():
        out = [n(torch.from_numpy(x), torch.from_numpy(s)) for n in networks]
    return (np.mean([c.numpy() for c, _ in out], 0), np.exp(np.mean([w.numpy() for _, w in out], 0).clip(-3, 3)))


def export(networks: list, path: Path) -> None:
    """Write the averaged networks as one ONNX file."""
    import torch

    class Average(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.networks = torch.nn.ModuleList(networks)

        def forward(self, x, s):
            out = [n(x, s) for n in self.networks]
            return (torch.stack([c for c, _ in out]).mean(0),
                    torch.stack([w for _, w in out]).mean(0).clamp(-3, 3).exp())

    x, s = torch.zeros(2, STEPS, CHANNELS), torch.zeros(2, STATICS)
    stocks = torch.export.Dim("stocks", min=1)
    torch.onnx.export(Average().eval(), (x, s), str(path), input_names=["x", "s"], output_names=["centre", "width"],
                      dynamic_shapes={"x": {0: stocks}, "s": {0: stocks}}, dynamo=True, external_data=False)


class Saved:
    """The exported network."""

    def __init__(self, path: Path):
        import onnxruntime

        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(self, x: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centre, width = self.session.run(["centre", "width"], {"x": x, "s": s})
        return centre, width
