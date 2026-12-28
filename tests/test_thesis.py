"""No private data required. PyTorch stays optional for the HTTP service."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
from backend.models.st_nha import MODELS, FoldedConv  # noqa: E402
from eval.thesis_data import GEO, Panel, transport  # noqa: E402
from eval.run_thesis import calibrate, measures, chunks, predict  # noqa: E402
from eval.thesis_gpu_summary import consistency  # noqa: E402
from eval.thesis_ablation import build, prepare, DROP  # noqa: E402


def test_wind_source_and_altitude():
    speed = np.zeros((1, len(GEO)), dtype=np.float32)
    direction = np.zeros_like(speed)
    np.testing.assert_allclose(transport(speed, direction)[0], np.eye(len(GEO)))
    i, j = map(list(GEO).index, ["郑州", "开封"])
    speed[0, i] = 3
    direction[0, i] = 270
    a = transport(speed, direction)[0]
    assert a[j, i] > 0 and a[i, j] == 0
    assert a[list(GEO).index("三门峡"), i] == 0
    direction[0, i] = 90
    assert transport(speed, direction)[0, j, i] == 0


def test_point_in_time_and_boundaries():
    p = Panel.__new__(Panel)
    p.time = pd.date_range("2022-01-01", periods=120, freq="h")
    p.x = torch.randn(120, len(GEO))
    p.spatial = p.x.clone()
    p.truth = p.x.clone()
    p.weather = torch.randn(120, len(GEO), 8)
    p.calendar = torch.randn(120, 6)
    ids = p.origins("2022-01-04", "2022-01-05", 72, 24, 24)
    assert ids.tolist() == [72]
    before = p.inputs(ids, 72, 24)
    standard = prepare(p, ids, "full")[0][0]
    isolated = prepare(p, ids, "no_transport")[0][0]
    oracle = prepare(p, ids, "weather_oracle")[0][0]
    torch.testing.assert_close(standard[1], before[1])
    torch.testing.assert_close(isolated[1], before[0])
    torch.testing.assert_close(oracle[-1][:, :72], standard[-1][:, :72])
    torch.testing.assert_close(
        oracle[-1][:, 72:, :5], p.weather[72:96, :, :5].transpose(0, 1)
    )
    torch.testing.assert_close(oracle[-1][:, 72:, 5:], standard[-1][:, 72:, 5:])
    for value in (p.x, p.spatial, p.weather, p.truth):
        value[72:] = float("nan")
    for old, new in zip(before, p.inputs(ids, 72, 24)):
        torch.testing.assert_close(old, new)
    assert len(p.origins("2022-01-04", "2022-01-05", 72, 24, 24)) == 0
    assert p.origins("2022-01-04", "2022-01-05", 72, 24, 24, False).tolist() == [72]


@pytest.mark.parametrize("variant", list(DROP))
def test_paired_initialization(variant):
    torch.manual_seed(42)
    full = build("full")
    torch.manual_seed(42)
    reduced = build(variant)
    assert len(reduced.layers) == 2
    expected = [b for b in full.layers if not isinstance(b, DROP[variant])]
    for actual, reference in zip(reduced.layers, expected):
        assert type(actual) is type(reference)
        torch.testing.assert_close(actual.state_dict(), reference.state_dict())


@pytest.mark.parametrize("name", list(MODELS))
def test_single_origin_and_gradients(name):
    model = MODELS[name](36, 12)
    inputs = (torch.randn(3, 36), torch.randn(3, 36), torch.randn(3, 48, 14))
    pred = model(*inputs)
    assert pred.shape == (3, 12)
    torch.testing.assert_close(
        pred[:1], model(*(v[:1] for v in inputs)), atol=1e-5, rtol=1e-5
    )
    pred.square().mean().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_folded_grid_no_wrap():
    layer = FoldedConv(k=1)
    captured = []
    layer.conv.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    x = torch.tensor([[1.0, 0.0, -1.0, 0.0] * 3])
    layer(x)
    grid = captured[0][0, 0]
    assert grid[4, 1] == 1 and grid[4, 2] == 0 and grid[4, 4] == 0
    assert grid[6, 4] == 1


def test_combination_and_missing_labels():
    y = torch.arange(24, dtype=torch.float32)[None, :].repeat(3, 1)
    y[0, 1] = torch.nan
    w = calibrate([y.nan_to_num(), y.nan_to_num() + 2], y)
    torch.testing.assert_close(w.sum(1), torch.ones(24))
    assert w[:, 0].min() > 0.99
    m = measures(y, y.nan_to_num() + 1)
    assert m["n"] == 71 and m["mae"] == 1 and np.isfinite(m["mape"])


def test_chunked_masked_gradient():
    x = (torch.randn(7, 36), torch.randn(7, 36), torch.randn(7, 48, 14))
    net = MODELS["TimesNet"](36, 12)
    y = torch.randn(7, 12)
    y[2:4, 3:] = torch.nan
    mask = y.isfinite()
    results = []
    for size in [None, 3]:
        net.zero_grad()
        for part in chunks(len(y), size):
            error = net(*(v[part] for v in x)) - y[part].nan_to_num()
            (error.square().masked_fill(~mask[part], 0).sum() / mask.sum()).backward()
        results.append([p.grad.clone() for p in net.parameters()])
    torch.testing.assert_close(*results, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        predict(net, [(x, y)], (20, 10)), predict(net, [(x, y)], (20, 10), 3)
    )


def test_metric_identity_with_zero_observations():
    y = torch.tensor([0.0, 1.0, 5.0, 8.0, 20.0, torch.nan])
    pred = torch.tensor([1.0, 2.0, 8.0, 4.0, 16.0, 12.0])
    m = measures(y, pred)
    check = consistency(y, m["mae"], m["rmse"])
    assert check["implied_r2"] == pytest.approx(m["r2"])
    assert check["mape_lower"] <= m["mape"]
