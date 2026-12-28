"""Frozen Beijing 6h forecasts, UCI 394 non-Beijing sites (Chen 2016, CC BY 4.0).

Get the official ZIP at https://doi.org/10.24432/C52K58 and place at .tmp/uci394.zip.
Requires bsdtar with RAR support; no archive member is executed or extracted to a source path.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .beijing_models import estimators
from .beijing_panel import periods, read_panel
from .run_pm_sequence import rows, metrics
from .sequence_pm import HORIZON, WINDOW

CITIES = ("Chengdu", "Guangzhou", "Shanghai", "Shenyang")
ARCHIVE_DIGEST = "3d1e830a3950fe8c92bd8d034644f91b6185280fe315ee4bc8814b88ef7c303b"


def read_external(path=Path(".tmp/uci394.zip")):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_DIGEST:
        raise ValueError("Verify UCI archive version before proceeding")
    with ZipFile(BytesIO(raw)) as z:
        rar = z.read("FiveCitiePMData.rar")
    # libarchive needs a seekable stream for this RAR version.
    rar_path = path.with_suffix(".rar")
    if not rar_path.exists():
        rar_path.write_bytes(rar)
    if rar_path.read_bytes() != rar:
        raise ValueError("Unexpected cached RAR")
    series = {}
    for city in CITIES:
        name = f"{city}PM20100101_20151231.csv"
        content = subprocess.run(
            ["tar", "-xOf", str(rar_path), name], capture_output=True, check=True
        ).stdout
        frame = pd.read_csv(BytesIO(content))
        times = pd.to_datetime(frame[["year", "month", "day", "hour"]])
        if times.duplicated().any():
            raise ValueError(f"Duplicate timestamps in {city}")
        for key in frame.columns:
            if key.startswith("PM_"):
                values = frame[key].set_axis(times).sort_index().asfreq("h")
                series[f"{city}/{key}"] = values.where(values >= 0)
    panel = pd.concat(series, names=["station", "time"]).to_frame("PM2.5")
    test = rows(panel)
    # Entire target period follows end of Beijing training. No Beijing validation labels used here.
    target_time = test.index.get_level_values("time") + pd.Timedelta(hours=HORIZON)
    return test[(target_time >= "2015-03-01") & (target_time < "2016-01-01")]


def report(frame, forecasts, threshold, cuts):
    actual = frame.target.to_numpy()
    scores = {}
    for name, p in forecasts.items():
        if p.shape != actual.shape or not np.isfinite(p).all():
            raise ValueError(f"{name}: incomplete paired predictions")
        scores[name] = metrics(actual, p, threshold, threshold)
        scores[name]["beijing_cut"] = metrics(actual, p, threshold, cuts[name])
    return scores


def run():
    from .sequence_pm import load_model, predict

    data = rows(read_panel())
    train = data[periods(data.index, HORIZON)["train"]]
    threshold = float(np.quantile(train.target, 0.95))
    saved = json.loads(Path("reports/round2-sequences.json").read_text(encoding="utf8"))
    if threshold != saved["train_p95"] or len(train) != saved["train_n"]:
        raise ValueError("Mismatch with Beijing calibration")
    cuts = {k: v["validation_calibrated"]["cut"] for k, v in saved["models"].items()}
    x = train.iloc[:, :-1].to_numpy(dtype=np.float32)
    tree = estimators()["hist_gb"].fit(x, train.target)
    net = {key: load_model(f".tmp/pm_{key}.pt") for key in ("lstm", "transformer")}
    frame = read_external()
    batch = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    preds = {"persistence": batch[:, -1], "hist_gb": tree.predict(batch).clip(0)}
    preds.update({name: predict(model, batch) for name, model in net.items()})
    out = {
        "source": "S. Chen (2016) UCI 394, doi:10.24432/C52K58, CC BY 4.0",
        "zip_sha256": ARCHIVE_DIGEST,
        "target_period": "2015-03-01 through 2015-12-31",
        "threshold": threshold,
        "horizon": HORIZON,
        "window": WINDOW,
        "all": report(frame, preds, threshold, cuts),
        "cities": {},
        "site_n": frame.groupby(level=0).size().to_dict(),
    }
    for city in CITIES:
        mask = frame.index.get_level_values(0).str.startswith(city + "/")
        out["cities"][city] = report(
            frame[mask], {k: v[mask] for k, v in preds.items()}, threshold, cuts
        )
    print(out["all"])
    Path("reports/round2-cities.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(2)
    with threadpool_limits(2):
        run()
