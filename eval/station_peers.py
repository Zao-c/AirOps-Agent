"""Learn co-movement on training data; construct strictly lagged peer signals."""
import pandas as pd


def peer_graph(pm, stop, k=3, min_pairs=1000):
    """pm has one column per station on a complete hourly grid."""
    if not pm.index.equals(pd.date_range(pm.index.min(), pm.index.max(), freq="h")):
        raise ValueError("Need a sorted hourly grid")
    changes = pm.loc[pm.index < stop].diff()
    corrs = changes.corr(min_periods=min_pairs)
    graph = {}
    for site in pm.columns:
        ranked = corrs[site].drop(site).dropna().nlargest(k)
        if len(ranked) != k:
            raise ValueError(f"Insufficient peers for {site}")
        graph[site] = ranked.to_dict()
    return graph


def peer_features(pm, graph):
    parts = {}
    for site, peers in graph.items():
        past = pm[list(peers)].shift(1)
        parts[site] = pd.DataFrame({
            "peer_mean": past.mean(axis=1),
            "peer_max": past.max(axis=1),
            "peer_gap": past.mean(axis=1) - pm[site].shift(1),
            "peer_delta1": past.diff().mean(axis=1),
            "peer_delta3": past.diff(3).mean(axis=1),
            "peer_delta3_max": past.diff(3).max(axis=1),
            "peer_count": past.count(axis=1),
        })
    return pd.concat(parts, names=["station", "time"]).astype("float32")
