"""Run metric-only baselines on all 90 RE2-OB cases and save results to results/."""

from pathlib import Path
import numpy as np
import pandas as pd

from faultgraph.data.loader import load_all_cases
from faultgraph.metrics import compute_metrics, rank_of_true_service
from faultgraph.models.baselines import (
    baro_robust,
    compute_type_iqr_floors,
    n_sigma_eps,
    n_sigma_typefloor,
    random_ranking,
)


def evaluate_method(cases: list, scorer_fn, method_name: str) -> list[dict]:
    records = []
    for data, label in cases:
        ranked = scorer_fn(data)
        rank = rank_of_true_service(ranked, label.service)
        records.append(
            {
                "method": method_name,
                "case_id": label.case_id,
                "service": label.service,
                "fault": label.fault,
                "rep": label.rep,
                "rank": rank,
            }
        )
    return records


def main() -> None:
    data_dir = Path("data")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    cases = load_all_cases(data_dir)
    print(f"Loaded {len(cases)} cases; services per case = {len(cases[0][0].services)}")

    type_floors, fallback_types = compute_type_iqr_floors([d for d, _ in cases])
    print("Type IQR floors:", {k: round(v, 4) for k, v in sorted(type_floors.items())})
    print("Metric types using 1.0 fallback:", fallback_types)

    all_records = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        all_records.extend(
            evaluate_method(cases, lambda d, r=rng: random_ranking(d, r), f"random_seed{seed}")
        )

    all_records.extend(evaluate_method(cases, n_sigma_eps, "n_sigma_eps"))
    all_records.extend(evaluate_method(cases, baro_robust, "baro_robust"))
    all_records.extend(
        evaluate_method(cases, lambda d: n_sigma_typefloor(d, type_floors), "n_sigma_typefloor")
    )

    raw_df = pd.DataFrame(all_records)
    raw_df["method_group"] = raw_df["method"].where(
        ~raw_df["method"].str.startswith("random_"), "random"
    )
    summary_rows = []
    for method, mdf in raw_df.groupby("method_group", sort=False):
        overall = compute_metrics(mdf["rank"].tolist())
        summary_rows.append({"method": method, "scope": "overall", "n": len(mdf), **overall})
        for fault, fdf in sorted(mdf.groupby("fault")):
            fmetrics = compute_metrics(fdf["rank"].tolist())
            summary_rows.append({"method": method, "scope": f"fault:{fault}", "n": len(fdf), **fmetrics})

    summary_df = pd.DataFrame(summary_rows)
    out_csv = results_dir / "baselines_re2ob.csv"
    summary_df.to_csv(out_csv, index=False, float_format="%.4f")

    print("\n=== Baseline Results (RE2-OB) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved summary to {out_csv}")


if __name__ == "__main__":
    main()
