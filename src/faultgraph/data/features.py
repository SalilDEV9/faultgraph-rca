"""Per-service feature extraction from type-floor-scaled deviations."""

import numpy as np
from faultgraph.data.loader import CaseData

METRIC_TYPES = [
    "cpu",
    "diskio",
    "error",
    "latency-50",
    "latency-90",
    "mem",
    "socket",
    "workload",
]


def extract_case_features(
    case: CaseData,
    type_floors: dict[str, float],
    include_missing_flags: bool = True,
    services: list[str] | None = None,
) -> np.ndarray:
    """Return X of shape (N, F) for a single case.

    For each metric type in METRIC_TYPES: max, mean, std of post-injection
    |x - median| / max(IQR, floor[type]), plus optional missing flag (1.0 if
    the service lacks that metric type or all post-injection values are NaN).
    """
    pre_mask = (case.time < case.inject_time).to_numpy()
    post_mask = (case.time >= case.inject_time).to_numpy()

    svc_list = services if services is not None else case.services
    n_services = len(svc_list)
    feats_per_type = 4 if include_missing_flags else 3
    x = np.zeros((n_services, len(METRIC_TYPES) * feats_per_type), dtype=np.float32)

    for i, svc in enumerate(svc_list):
        if svc not in case.metrics_by_service:
            if include_missing_flags:
                for t_idx in range(len(METRIC_TYPES)):
                    x[i, t_idx * feats_per_type + 3] = 1.0
            continue
        df = case.metrics_by_service[svc]
        for t_idx, mtype in enumerate(METRIC_TYPES):
            base = t_idx * feats_per_type
            if mtype not in df.columns:
                if include_missing_flags:
                    x[i, base + 3] = 1.0
                continue

            vals = df[mtype].to_numpy(dtype=float)
            pre = vals[pre_mask]
            post = vals[post_mask]
            if np.all(np.isnan(pre)) or np.all(np.isnan(post)):
                if include_missing_flags:
                    x[i, base + 3] = 1.0
                continue

            med = float(np.nanmedian(pre))
            iqr = float(np.nanpercentile(pre, 75) - np.nanpercentile(pre, 25))
            scale = max(iqr, type_floors[mtype])
            z_post = np.abs((post - med) / scale)
            z_valid = z_post[np.isfinite(z_post)]
            if z_valid.size == 0:
                if include_missing_flags:
                    x[i, base + 3] = 1.0
                continue

            x[i, base + 0] = float(np.max(z_valid))
            x[i, base + 1] = float(np.mean(z_valid))
            x[i, base + 2] = float(np.std(z_valid))

    return np.log1p(np.maximum(x, 0.0))
