"""Henan hourly panel. Times denote local wall time, origins the first unseen hour."""

import numpy as np
import pandas as pd
import torch

from backend.models.henan import GEO, LIMIT, read, ROOT as ROOT


def transport(level, angle):
    # Rows receive from columns. Weather direction indicates where wind comes FROM.
    lat, lon, alt = np.array(list(GEO.values()), dtype=np.float32).T
    north = (lat[:, None] - lat) * 111
    east = (lon[:, None] - lon) * 111 * np.cos(np.deg2rad((lat[:, None] + lat) / 2))
    dist = np.maximum(np.hypot(north, east), 1)
    theta = np.deg2rad(angle[:, None, :])
    projection = -(np.sin(theta) * east + np.cos(theta) * north) / dist
    weight = level[:, None, :] / dist
    edges = (weight * projection > 0.005) & (np.abs(alt[:, None] - alt) <= 200)
    a = edges * weight + np.eye(len(lat), dtype=np.float32)
    scale = a.sum(-1) ** -0.5
    return a * scale[:, :, None] * scale[:, None, :]


class Panel:
    def __init__(self, target, stats=None, *, minmax=False, fill_mean=None):
        year = 2019 if stats is None else 2024
        end = "2023" if year == 2019 else "2025"
        self.time = pd.date_range(str(year), end, freq="h", inclusive="left")
        keys = ["time", "cityname"]
        data = read("空气质量", year, keys + [target]).join(
            read("气象", year, keys + ["temp", "rain", "windangle", "windlevel"]),
            how="outer",
        )
        data = data.reindex(
            pd.MultiIndex.from_product([self.time, list(GEO)], names=keys)
        )

        def grid(k):
            return data[k].to_numpy(dtype="float32").reshape(len(self.time), -1)

        y = grid(target)
        y = np.where((y >= 0) & (y <= LIMIT[target]), y, np.nan)
        if stats is None:
            train = y[self.time < "2022-04-01"]
            if minmax:
                stats = (
                    float(np.nanmin(train)),
                    float(np.nanmax(train) - np.nanmin(train)),
                )
            else:
                stats = float(np.nanmean(train)), float(np.nanstd(train))
        self.stats = stats
        self.truth = torch.from_numpy(y)
        z = (y - stats[0]) / stats[1]
        fallback = 0 if fill_mean is None else (fill_mean - stats[0]) / stats[1]
        self.x = torch.tensor(pd.DataFrame(z).ffill(limit=6).fillna(fallback).values)

        def weather(k, upper, fallback=0, lower=0):
            a = grid(k)
            a = pd.DataFrame(np.where((a >= lower) & (a <= upper), a, np.nan))
            return a.ffill(limit=6).fillna(fallback).values

        level = weather("windlevel", 17)
        angle = weather("windangle", 360)
        g = torch.tensor(transport(level, angle))
        self.spatial = (g @ self.x.unsqueeze(-1)).squeeze(-1)
        geo = np.array(list(GEO.values()), dtype="float32")
        geo = (geo - geo.mean(0)) / geo.std(0)
        self.weather = torch.tensor(
            np.stack(
                [
                    weather("temp", 60, 15, -60) / 30,
                    weather("rain", 500) > 0,
                    level / 5,
                    np.sin(np.deg2rad(angle)),
                    np.cos(np.deg2rad(angle)),
                    *[np.broadcast_to(v, y.shape) for v in geo.T],
                ],
                axis=-1,
            ),
            dtype=torch.float32,
        )
        phases = (
            np.stack(
                [
                    self.time.hour / 24,
                    self.time.dayofweek / 7,
                    self.time.dayofyear / 365.25,
                ],
                1,
            )
            * 2
            * np.pi
        )
        self.calendar = torch.tensor(
            np.c_[np.sin(phases), np.cos(phases)], dtype=torch.float32
        )

    def origins(self, start, end, look, horizon, stride, require_truth=True):
        left, right = self.time.searchsorted([pd.Timestamp(start), pd.Timestamp(end)])
        ids = torch.arange(max(left, look), right - horizon + 1, stride)
        # Never select origins based on future pollution levels.
        valid = self.truth.isfinite().float().mean(1)
        keep = (valid.unfold(0, look, 1)[ids - look].mean(1) >= 0.9) & (
            valid[ids - 1] >= 0.8
        )
        if require_truth:
            keep &= valid.unfold(0, horizon, 1)[ids].mean(1) > 0
        return ids[keep]

    def inputs(self, ids, look, horizon):
        past = ids[:, None] + torch.arange(-look, 0)

        def series(a):
            return a[past].transpose(1, 2).flatten(0, 1)

        w = series(self.weather)
        # Calendar is known in advance. Use last observed weather throughout the forecast.
        w = torch.cat([w, w[:, -1:].expand(-1, horizon, -1)], 1)
        c = self.calendar[
            ids[:, None] + torch.arange(-look, horizon)
        ].repeat_interleave(len(GEO), 0)
        return series(self.x), series(self.spatial), torch.cat([w, c], 2)

    def labels(self, ids, horizon):
        return (
            self.truth[ids[:, None] + torch.arange(horizon)]
            .transpose(1, 2)
            .flatten(0, 1)
        )
