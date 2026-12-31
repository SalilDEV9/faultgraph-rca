"""Metric-only baseline scorers for root-cause localisation."""

import numpy as np
import pandas as pd
from baro.root_cause_analysis import robust_scorer
from faultgraph.data.loader import CaseData


def random_ranking(case: CaseData, rng: np.random.Generator) -> list[str]:
    """Return services in a random order."""
    idx = rng.permutation(len(case.services))
    return [case.services[i] for i in idx]


def _pre_post_split(case: CaseData) -> tuple[np.ndarray, np.ndarray]:
    pre_mask = (case.time < case.inject_time).to_numpy()
    post_mask = (case.time >= case.inject_time).to_numpy()
    if not pre_mask.any() or not post_mask.any():
        raise ValueError("Case must have both pre-injection and post-injection samples.")
    return pre_mask, post_mask


def n_sigma_eps(case: CaseData, iqr_floor: float = 1e-6) -> list[str]:
    """Rank services by largest post-injection |x - median| / max(IQR, iqr_floor)."""
    pre_mask, post_mask = _pre_post_split(case)
    scores: dict[str, float] = {}
    for svc in case.services:
        vals = case.metrics_by_service[svc].to_numpy(dtype=float)
        pre, post = vals[pre_mask], vals[post_mask]
        med = np.nanmedian(pre, axis=0)
        iqr = np.nanpercentile(pre, 75, axis=0) - np.nanpercentile(pre, 25, axis=0)
        scale = np.maximum(iqr, iqr_floor)
        z_post = np.abs((post - med) / scale)
        max_dev = float(np.nanmax(z_post)) if z_post.size > 0 else 0.0
        scores[svc] = max_dev if np.isfinite(max_dev) else 0.0
    return sorted(case.services, key=lambda s: (-scores[s], s))


# Alias for backwards compatibility
n_sigma_scorer = n_sigma_eps


def n_sigma_unitfloor(case: CaseData) -> list[str]:
    """Rank services by largest post-injection |x - median| / scale, with scale=1.0 when IQR==0."""
    pre_mask, post_mask = _pre_post_split(case)
    scores: dict[str, float] = {}
    for svc in case.services:
        vals = case.metrics_by_service[svc].to_numpy(dtype=float)
        pre, post = vals[pre_mask], vals[post_mask]
        med = np.nanmedian(pre, axis=0)
        iqr = np.nanpercentile(pre, 75, axis=0) - np.nanpercentile(pre, 25, axis=0)
        scale = np.where(iqr == 0.0, 1.0, iqr)
        z_post = np.abs((post - med) / scale)
        max_dev = float(np.nanmax(z_post)) if z_post.size > 0 else 0.0
        scores[svc] = max_dev if np.isfinite(max_dev) else 0.0
    return sorted(case.services, key=lambda s: (-scores[s], s))


def baro_official(case: CaseData) -> list[str]:
    """Official BARO robust_scorer (phamquiluan/baro @ e35f4ec, MIT License).

    Ranks each service by its highest-ranked metric in robust_scorer's output;
    services with no ranked metric are placed last.
    """
    cols: dict[str, np.ndarray] = {"time": case.time.to_numpy()}
    for svc in case.services:
        svc_df = case.metrics_by_service[svc]
        for col in svc_df.columns:
            cols[f"{svc}_{col}"] = svc_df[col].to_numpy()
    df = pd.DataFrame(cols)

    res = robust_scorer(df, inject_time=case.inject_time)
    ranked_services: list[str] = []
    seen: set[str] = set()
    for metric_name in res.get("ranks", []):
        if "_" not in metric_name:
            continue
        svc = metric_name.split("_", 1)[0]
        if svc in case.metrics_by_service and svc not in seen:
            seen.add(svc)
            ranked_services.append(svc)

    # Services with no ranked metric go last in deterministic order
    for svc in case.services:
        if svc not in seen:
            ranked_services.append(svc)
    return ranked_services


def compute_type_iqr_floors(cases: list[CaseData]) -> tuple[dict[str, float], list[str]]:
    """Compute median of nonzero pre-injection IQRs per metric type across all cases.

    If a metric type has no nonzero pre-injection IQR in any case (e.g. `error`
    counts), fall back to floor = 1.0. Decided before seeing n_sigma_typefloor scores.
    """
    nonzero_iqrs: dict[str, list[float]] = {}
    all_types: set[str] = set()
    for case in cases:
        pre_mask = (case.time < case.inject_time).to_numpy()
        for svc in case.services:
            df = case.metrics_by_service[svc]
            pre = df.to_numpy(dtype=float)[pre_mask]
            iqr = np.nanpercentile(pre, 75, axis=0) - np.nanpercentile(pre, 25, axis=0)
            for mtype, val in zip(df.columns, iqr):
                all_types.add(mtype)
                if np.isfinite(val) and val > 0.0:
                    nonzero_iqrs.setdefault(mtype, []).append(float(val))

    floors: dict[str, float] = {}
    fallback_types: list[str] = []
    for mtype in sorted(all_types):
        if mtype in nonzero_iqrs:
            floors[mtype] = float(np.median(nonzero_iqrs[mtype]))
        else:
            floors[mtype] = 1.0
            fallback_types.append(mtype)

    return floors, fallback_types


def n_sigma_typefloor(
    case: CaseData, type_floors: dict[str, float], floor_scale: float = 1.0
) -> list[str]:
    """Rank services using scale = max(IQR, floor_scale * floor[metric_type])."""
    pre_mask, post_mask = _pre_post_split(case)
    scores: dict[str, float] = {}
    for svc in case.services:
        df = case.metrics_by_service[svc]
        vals = df.to_numpy(dtype=float)
        pre, post = vals[pre_mask], vals[post_mask]
        med = np.nanmedian(pre, axis=0)
        iqr = np.nanpercentile(pre, 75, axis=0) - np.nanpercentile(pre, 25, axis=0)
        floors = np.array([type_floors[m] * floor_scale for m in df.columns], dtype=float)
        scale = np.maximum(iqr, floors)
        z_post = np.abs((post - med) / scale)
        max_dev = float(np.nanmax(z_post)) if z_post.size > 0 else 0.0
        scores[svc] = max_dev if np.isfinite(max_dev) else 0.0
    return sorted(case.services, key=lambda s: (-scores[s], s))
