"""Direct prediction at three leads with separate level and surge estimators."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .alert_transfer import counts, cutoff
from .beijing_models import estimators
from .event_alerts import evaluate_events
from .history_fallback import dispatch, explain, with_cuts
from .run_round3_beijing import WEATHER, GASES_AND_PM
from .seasonal_budget import allowance, lock
from .station_peers import peer_features

LEVEL = 240
LEADS = (1, 3, 6)


def design(panel, graph):
    """One shared issue index. A missing future label must not remove an issue."""
    pm = panel["PM2.5"]
    grouped = pm.groupby(level="station")
    x = pd.DataFrame({f"lag_{i}": grouped.shift(i) for i in reversed(range(24))}).dropna()
    return x.join(panel[WEATHER + GASES_AND_PM]).join(peer_features(pm.unstack("station"), graph))


def target(panel, x, lead):
    return panel["PM2.5"].groupby(level="station").shift(-lead).loc[x.index]


def surge(x, y):
    return (y.ge(LEVEL) & (y - x.lag_0 >= 100) & (x.lag_0 < LEVEL)).where(y.notna()).astype(float)


def train(x, y):
    known = y.notna()
    alert = known & x.lag_0.lt(LEVEL)
    model = estimators()["hist_gb"].fit(
        x[known].to_numpy(np.float32), y[known], sample_weight=np.where(y[known] >= LEVEL, 2., 1.))
    cls = HistGradientBoostingClassifier(max_iter=65, learning_rate=.10, max_leaf_nodes=23,
                                         min_samples_leaf=45, early_stopping=False, random_state=42)
    cls.fit(x[alert].to_numpy(np.float32), surge(x, y)[alert].to_numpy(bool))
    return model, cls


def probabilities(cls, x, y):
    below = x.lag_0.lt(LEVEL)
    prob = cls.predict_proba(x[below].to_numpy(np.float32))[:, 1]
    return pd.DataFrame({"prob": prob, "truth": surge(x, y)[below]})


def calibrate(valid, history, lead, boundary):
    known = valid.dropna()
    labels = known.truth.to_numpy(bool)
    threshold = cutoff(labels, known.prob.to_numpy(), allowance(int((~labels).sum())))
    return lock(history, pd.Timestamp(boundary), threshold, lead)


def distribution(x, y, lead):
    known = y.notna()
    high = y >= LEVEL
    pos = surge(x, y).eq(1.)
    dates = x.index.get_level_values("time") + pd.Timedelta(hours=lead)
    return dict(windows=int(known.sum()), high=int(high.sum()), below=int((known & x.lag_0.lt(LEVEL)).sum()),
                positive=int(pos.sum()), positive_days=int(dates[pos].normalize().nunique()),
                peak=float(y.max()), local_pm10_500=int((x.PM10 >= 500).sum()),
                local_pm10_known=int(x.PM10.notna().sum()),
                extreme_before_surge=int(((x.PM10 >= 500) & pos).sum()))


def errors(y, pred):
    err = (y - pred).dropna()
    return dict(n=len(err), mae=float(err.abs().mean()), rmse=float(np.sqrt(err.pow(2).mean())),
                high_mae=float(err[y.loc[err.index] >= LEVEL].abs().mean()) if y.ge(LEVEL).any() else None)


def levels(models, x, y):
    prediction = models[0].predict(x.to_numpy(np.float32)).clip(0)
    return pd.DataFrame(dict(y=y, persistence=x.lag_0, forecast=prediction)).dropna()


def compare(level, lead):
    result = {}
    for h, data in level.items():
        keys = data.index.set_levels(data.index.levels[1] + pd.Timedelta(hours=h), level=1)
        result[h] = data.set_axis(keys)
    keys = result[lead].index
    for data in result.values():
        keys = keys.intersection(data.index)
    frame = result[lead].loc[keys]
    if not all(data.loc[keys].y.equals(frame.y) for data in result.values()):
        raise AssertionError("Target alignment changed")
    return {name: errors(frame.y, frame[name]) for name in ("forecast", "persistence")}


def alarms(pm, frame, plan, lead):
    decisions, quarterly = dispatch(with_cuts(frame, plan, 24), lead)
    known = decisions.truth.notna()
    flags = decisions.issued[known]
    windows = {}
    audit = evaluate_events(pm, flags, lead=lead, surge_windows=windows)
    reasons, records = explain(decisions, windows, pm)
    metrics = audit["surge"]
    if (len(records) != metrics["events"] or metrics["hits"] != reasons.get("hit", 0)
            or metrics["uncovered"] != reasons.get("no_history", 0)):
        raise AssertionError("Inconsistent event audit")
    return dict(surge=metrics, records=records, reasons=reasons, quarters=quarterly,
                hourly=counts(decisions.truth[known].to_numpy(bool), flags.to_numpy()),
                unknown_target_alarms=int(decisions.issued[~known].sum()))
