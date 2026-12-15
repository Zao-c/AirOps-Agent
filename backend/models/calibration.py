"""Conservative per-lead calibration using only issue-time evidence."""
import numpy as np
import pandas as pd

from .features import local_hour

HISTORY_HOURS = 240
MIN_SAMPLES = 12
VALIDATION_HOURS = 24
MAX_CORRECTION = 30.0


def observation_shift_evidence(target, peers):
    """Paired target/neighbor gaps give candidate evidence, not causal attribution."""
    target, peers = np.asarray(target), np.asarray(peers)
    if len(target) < 72:
        return {"status": "insufficient_peer_evidence"}

    def stats(start, stop):
        pairs = []
        for value, neighbors in zip(target[start:stop], peers[start:stop], strict=True):
            available = neighbors[np.isfinite(neighbors)]
            if np.isfinite(value) and len(available) >= 2:
                pairs.append((float(value), float(np.median(available))))
        if len(pairs) < MIN_SAMPLES:
            return None
        pair = np.asarray(pairs)
        return (float(np.median(pair[:, 0] - pair[:, 1])),
                float(np.median(pair[:, 0])), float(np.median(pair[:, 1])), len(pairs))

    reference, recent = stats(-72, -48), stats(-24, None)
    if reference is None or recent is None:
        return {"status": "insufficient_peer_evidence"}
    gap = recent[0] - reference[0]
    target_change, peer_change = recent[1] - reference[1], recent[2] - reference[2]
    suspected = abs(gap) >= 20 and abs(peer_change) <= max(10, 0.5 * abs(target_change))
    return {"status": "observation_shift_suspected" if suspected else "regional_or_model_candidate",
            "gap_change": round(gap, 3), "target_change": round(target_change, 3),
            "peer_change": round(peer_change, 3),
            "reference_pairs": reference[3], "recent_pairs": recent[3]}


def calibrate_by_lead(residuals_by_lead, forecast, as_of, evidence):
    """Fit before the first validation origin; evaluate on later observed labels."""
    origin = local_hour(as_of)
    validation_start = origin - pd.Timedelta(hours=VALIDATION_HOURS - 1)
    result = {"method": "lead_specific_v1", "forecast": [dict(p) for p in forecast],
              "applied": False, "bias": 0.0, "before_mae": None, "after_mae": None,
              "scored_hours": 0, "lead_results": [], "evidence": evidence,
              "interval_basis": "shifted_original_empirical_bounds"}
    if evidence["status"] != "regional_or_model_candidate":
        result["reason"] = evidence["status"]
        return result
    before_all, after_all, accepted_corrections = [], [], []
    for index, point in enumerate(forecast):
        lead = index + 1
        fit_cutoff = validation_start - pd.Timedelta(hours=lead)
        rows = {}
        for row in residuals_by_lead.get(lead, []):
            stamp = local_hour(row["timestamp"])
            if (origin - pd.Timedelta(hours=HISTORY_HOURS) < stamp <= origin
                    and np.isfinite([row["observed"], row["predicted"]]).all()):
                rows[stamp] = row
        fit = [row for stamp, row in sorted(rows.items()) if stamp <= fit_cutoff]
        validation = [row for stamp, row in sorted(rows.items()) if stamp >= validation_start]
        detail = {"lead_hours": lead, "fit_count": len(fit), "validation_count": len(validation),
                  "fit_cutoff": fit_cutoff.isoformat(), "accepted": False, "correction": 0.0}
        if min(len(fit), len(validation)) < MIN_SAMPLES:
            detail["reason"] = "insufficient_samples"
        else:
            residuals = [row["observed"] - row["predicted"] for row in fit]
            correction = float(np.clip(0.5 * np.median(residuals), -MAX_CORRECTION, MAX_CORRECTION))
            observed = np.asarray([row["observed"] for row in validation])
            predicted = np.asarray([row["predicted"] for row in validation])
            before = np.abs(observed - predicted)
            candidate = np.abs(observed - np.maximum(0, predicted + correction))
            base_mae, candidate_mae = float(before.mean()), float(candidate.mean())
            accepted = base_mae - candidate_mae >= max(0.5, 0.05 * base_mae)
            detail.update(accepted=bool(accepted), candidate_correction=round(correction, 3),
                          correction=round(correction, 3) if accepted else 0.0,
                          before_mae=round(base_mae, 3), candidate_mae=round(candidate_mae, 3),
                          reason="validated" if accepted else "validation_gate")
            before_all.extend(before.tolist())
            after_all.extend((candidate if accepted else before).tolist())
            if accepted:
                accepted_corrections.append(correction)
                result["forecast"][index].update({
                    field: round(max(0.0, point[field] + correction), 3)
                    for field in ("pm25", "lower", "upper")
                })
        result["lead_results"].append(detail)
    if before_all:
        result.update(before_mae=round(float(np.mean(before_all)), 3),
                      after_mae=round(float(np.mean(after_all)), 3), scored_hours=len(before_all))
    if accepted_corrections:
        result.update(applied=True, bias=round(float(np.mean(accepted_corrections)), 3))
    result["reason"] = "validated_leads" if result["applied"] else "no_validated_leads"
    return result
