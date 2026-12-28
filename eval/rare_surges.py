"""Frozen weighting, calibration and decision policy for rare-event comparisons."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from .alert_transfer import cutoff
from .seasonal_budget import allowance


def weights(labels):
    positive = int(labels.sum())
    if not 0 < positive < len(labels):
        raise ValueError("Training requires both classes")
    factor = min(30., np.sqrt((len(labels) - positive) / positive))
    return np.where(labels, factor, 1.)


def platt(scores, labels):
    if len(np.unique(labels)) != 2:
        raise ValueError("Calibration requires both classes")
    model = LogisticRegression(C=1., max_iter=300).fit(np.asarray(scores).reshape(-1, 1), labels)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        return dict(mode="constant", slope=0., intercept=float(np.log(labels.mean()/(1-labels.mean()))))
    return dict(mode="platt", slope=slope, intercept=float(model.intercept_[0]))


def map_scores(scores, params):
    from scipy.special import expit
    return expit(scores * params["slope"] + params["intercept"])


def policy(frame):
    known = frame.dropna()
    labels = known.truth.to_numpy(bool)
    if not labels.any():
        raise ValueError("Cannot choose a threshold without positives")
    limit = allowance(int((~labels).sum()))
    threshold = cutoff(labels, known.prob.to_numpy(), limit)
    return {q: {"cuts": {"capped": float(threshold)}} for q in range(1, 5)}


def quality(frame):
    known = frame.dropna()
    y = known.truth.to_numpy(bool)
    p = known.prob.to_numpy(float)
    return dict(n=len(y), positive=int(y.sum()), base_rate=float(y.mean()), mean_p=float(p.mean()),
                brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p, labels=[False, True])),
                average_precision=float(average_precision_score(y, p)) if y.any() else None,
                saturated=int(((p == 0) | (p == 1)).sum()))
