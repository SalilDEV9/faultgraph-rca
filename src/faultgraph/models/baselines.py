"""Metric-only baseline scorers for root-cause localisation."""

import numpy as np
from faultgraph.data.loader import CaseData


def random_ranking(case: CaseData, rng: np.random.Generator) -> list[str]:
    """Return services in a random order."""
    idx = rng.permutation(len(case.services))
    return [case.services[i] for i in idx]


def n_sigma_scorer(case: CaseData, iqr_floor: float = 1e-6) -> list[str]:
    """Rank services by their largest post-injection absolute standardized deviation.

    For each service and each of its metrics, compute median and IQR on pre-injection
    samples (time < inject_time), floor the IQR at `iqr_floor`, and take the maximum
    |(x - median) / iqr| over post-injection samples (time >= inject_time).
    """
    pre_mask = (case.time < case.inject_time).to_numpy()
    post_mask = (case.time >= case.inject_time).to_numpy()

    if not pre_mask.any() or not post_mask.any():
        raise ValueError("Case must have both pre-injection and post-injection samples.")

    scores: dict[str, float] = {}
    for svc in case.services:
        df = case.metrics_by_service[svc]
        vals = df.to_numpy(dtype=float)  # (T, M)
        pre = vals[pre_mask]
        post = vals[post_mask]

        med = np.nanmedian(pre, axis=0)
        q75 = np.nanpercentile(pre, 75, axis=0)
        q25 = np.nanpercentile(pre, 25, axis=0)
        iqr = np.maximum(q75 - q25, iqr_floor)

        z_post = np.abs((post - med) / iqr)
        max_dev = float(np.nanmax(z_post)) if z_post.size > 0 else 0.0
        scores[svc] = max_dev if np.isfinite(max_dev) else 0.0

    # Sort descending by score, tie-breaking deterministically by service name
    return sorted(case.services, key=lambda s: (-scores[s], s))
