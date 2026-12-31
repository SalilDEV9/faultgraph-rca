"""Diagnose which service and metric win 1st place in n_sigma_scorer."""

from pathlib import Path
import numpy as np
import pandas as pd

from faultgraph.data.loader import load_all_cases


def main() -> None:
    cases = load_all_cases(Path("data"))
    iqr_floor = 1e-6
    rows = []

    for data, label in cases:
        pre_mask = (data.time < data.inject_time).to_numpy()
        post_mask = (data.time >= data.inject_time).to_numpy()

        best_svc = None
        best_metric = None
        best_iqr = None
        best_score = -1.0

        for svc in data.services:
            df = data.metrics_by_service[svc]
            vals = df.to_numpy(dtype=float)
            pre = vals[pre_mask]
            post = vals[post_mask]

            med = np.nanmedian(pre, axis=0)
            q75 = np.nanpercentile(pre, 75, axis=0)
            q25 = np.nanpercentile(pre, 25, axis=0)
            raw_iqr = q75 - q25
            iqr = np.maximum(raw_iqr, iqr_floor)

            z_post = np.abs((post - med) / iqr)
            if z_post.size == 0 or np.all(np.isnan(z_post)):
                continue
            flat_idx = int(np.nanargmax(z_post))
            _, col_idx = np.unravel_index(flat_idx, z_post.shape)
            score = float(z_post.flat[flat_idx])
            if score > best_score:
                best_score = score
                best_svc = svc
                best_metric = df.columns[col_idx]
                best_iqr = float(raw_iqr[col_idx])

        rows.append(
            {
                "case_id": label.case_id,
                "true_service": label.service,
                "top_service": best_svc,
                "top_metric": best_metric,
                "pre_iqr": best_iqr,
                "score": best_score,
            }
        )

    res = pd.DataFrame(rows)
    print("Top-ranked services (count):")
    print(res["top_service"].value_counts().to_string())
    print("\nTop-ranked metrics (count):")
    print(res["top_metric"].value_counts().to_string())
    print(f"\nCases with pre_iqr == 0.0: {(res['pre_iqr'] == 0.0).sum()} / {len(res)}")
    print("\nSample (first 15 cases):")
    print(res.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
