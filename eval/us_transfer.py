"""Frozen Beijing models and the pre-specified rolling rule on California 2018."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .run_pm_sequence import metrics, rows

ARCHIVE = Path(".tmp/hourly_88101_2018.zip")
FIELDS = ["State Code", "County Code", "Site Num", "POC", "Date GMT", "Time GMT",
          "Sample Measurement", "Units of Measure"]


def clean(data, year=2018, *, exclude_off_hour=False):
    if not data["Units of Measure"].eq("Micrograms/cubic meter (LC)").all():
        raise ValueError("Unexpected PM unit")
    site = ["County Code", "Site Num"]
    data = data.loc[data.POC.eq(data.groupby(site).POC.transform("min"))].copy()
    data["time"] = pd.to_datetime(data["Date GMT"] + " " + data["Time GMT"],
                                  format="%Y-%m-%d %H:%M")
    data = data[data.time.dt.year == year].copy()
    off_hour = data.time.dt.minute.ne(0)
    if off_hour.any() and not exclude_off_hour:
        raise ValueError("Expected on-the-hour observations")
    excluded = data.loc[off_hour, "Time GMT"].str[-2:].value_counts().to_dict()
    data = data.loc[~off_hour].copy()
    data["station"] = data["County Code"].astype(str) + "/" + data["Site Num"].astype(str)
    pm = data["Sample Measurement"]
    repeats = data.duplicated(["station", "time"], keep=False)
    data["PM2.5"] = pm.where(np.isfinite(pm) & pm.ge(0) & ~repeats)
    grid = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    index = pd.MultiIndex.from_product([sorted(data.station.unique()), grid],
                                       names=["station", "time"])
    panel = data.drop_duplicates(["station", "time"]).set_index(["station", "time"])
    return panel[["PM2.5"]].reindex(index), {
        "selected_records": len(data), "repeated_records": int(repeats.sum()),
        "negative": int(pm.lt(0).sum()), "stations": int(data.station.nunique()),
        "valid_observations": int(data["PM2.5"].count()),
        "excluded_by_minute": excluded,
    }


def read_ca(path=ARCHIVE, year=2018, *, exclude_off_hour=False):
    with ZipFile(path) as archive, archive.open(path.stem + ".csv") as src:
        chunks = pd.read_csv(src, usecols=FIELDS, chunksize=100000, encoding="latin1")
        return clean(pd.concat([c[c["State Code"] == 6] for c in chunks], ignore_index=True),
                     year, exclude_off_hour=exclude_off_hour)


def score(df, level, cuts):
    y = df.target.to_numpy()
    result = {}
    for name, cut in cuts.items():
        result[name] = metrics(y, df[name].to_numpy(), level, cut)
    limit = level + df.weight.to_numpy() * (cuts["transformer"] - level)
    alert = df.blend.to_numpy() >= limit
    result["blend"].update(fp_adaptive=int((alert & (y < level)).sum()),
                           fn_adaptive=int((~alert & (y >= level)).sum()),
                           mean_weight=float(df.weight.mean()))
    return result


def run():
    import torch

    from .rolling_blend import blend_site
    from .sequence_pm import HORIZON, load_model, predict

    torch.set_num_threads(2)
    panel, audit = read_ca()
    frame = rows(panel)
    saved = json.loads(Path("reports/round2-sequences.json").read_text(encoding="utf8"))
    level = saved["train_p95"]
    cuts = {"base": level, "blend": level}
    x = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    results = frame[["target"]].copy()
    # Audit only. Never pass future observations to prediction or weight selection.
    results["before_target"] = panel["PM2.5"].groupby(level=0).shift(1 - HORIZON).reindex(frame.index)
    results["base"] = x[:, -1]
    for family in ("lstm", "transformer"):
        cuts[family] = saved["models"][family]["validation_calibrated"]["cut"]
        results[family] = predict(load_model(f".tmp/pm_{family}.pt"), x)
    results["deep"] = results.transformer
    pieces = []
    for station, group in results.groupby(level=0):
        local = group.droplevel(0).copy()
        local["blend"], local["weight"] = blend_site(local)
        local["station"] = station
        pieces.append(local)
    df = pd.concat(pieces)
    high = df[df.target >= level]
    sustained = high[high.before_target >= level]
    missed = high[high.transformer < cuts["transformer"]]
    worst = missed.sort_values("target", ascending=False).head(1).reset_index()
    out = {
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "audit": audit, "eligible_sites": len(pieces), "high_sites": int(high.station.nunique()),
        "high_target_days": int((high.index + pd.Timedelta(hours=HORIZON)).normalize().nunique()),
        "observed_high_hours": int(panel["PM2.5"].ge(level).sum()),
        "retrospective_consecutive_high": score(sustained, level, cuts) if len(sustained) else None,
        "all": score(df, level, cuts),
        "by_target_month": {str(m): score(g, level, cuts)
                            for m, g in df.groupby((df.index + pd.Timedelta(hours=HORIZON)).month)},
        "largest_missed_transformer": json.loads(worst.to_json(orient="records", date_format="iso")),
    }
    Path("reports/round3-external.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print({k: v for k, v in out.items() if k != "by_target_month"})


if __name__ == "__main__":
    run()
