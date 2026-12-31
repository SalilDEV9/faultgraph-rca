"""Run metric-only baselines on all 90 RE2-OB cases and save results to results/."""

from pathlib import Path
import numpy as np
import pandas as pd

from faultgraph.data.loader import load_all_cases
from faultgraph.metrics import compute_metrics, rank_of_true_service
from faultgraph.models.baselines import (
    baro_official,
    compute_type_iqr_floors,
    n_sigma_eps,
    n_sigma_typefloor,
    n_sigma_unitfloor,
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


def bootstrap_ac1_ci(
    mdf: pd.DataFrame, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """Bootstrap 95% CI for AC@1 by resampling (service, fault) groups."""
    groups = [gdf["rank"].to_numpy() == 1 for _, gdf in mdf.groupby(["service", "fault"])]
    n_groups = len(groups)
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n_groups, size=n_groups)
        sampled = np.concatenate([groups[j] for j in idx])
        boot_vals[i] = float(sampled.mean())
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(hi)


def run_system(prefix: str, out_name: str) -> None:
    data_dir = Path("data")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    cases = load_all_cases(data_dir, prefix=prefix)
    print(f"\n=== {prefix} ===")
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
    all_records.extend(evaluate_method(cases, n_sigma_unitfloor, "n_sigma_unitfloor"))
    all_records.extend(evaluate_method(cases, baro_official, "baro_official"))
    all_records.extend(
        evaluate_method(
            cases, lambda d: n_sigma_typefloor(d, type_floors, floor_scale=0.1), "n_sigma_typefloor_x0.1"
        )
    )
    all_records.extend(
        evaluate_method(
            cases, lambda d: n_sigma_typefloor(d, type_floors, floor_scale=1.0), "n_sigma_typefloor"
        )
    )
    all_records.extend(
        evaluate_method(
            cases, lambda d: n_sigma_typefloor(d, type_floors, floor_scale=10.0), "n_sigma_typefloor_x10"
        )
    )

    raw_df = pd.DataFrame(all_records)
    raw_df["method_group"] = raw_df["method"].where(
        ~raw_df["method"].str.startswith("random_"), "random"
    )
    summary_rows = []
    for method, mdf in raw_df.groupby("method_group", sort=False):
        overall = compute_metrics(mdf["rank"].tolist())
        ci_lo, ci_hi = bootstrap_ac1_ci(mdf)
        summary_rows.append(
            {
                "method": method,
                "scope": "overall",
                "n": len(mdf),
                **overall,
                "AC@1_ci95_lo": ci_lo,
                "AC@1_ci95_hi": ci_hi,
            }
        )
        for fault, fdf in sorted(mdf.groupby("fault")):
            fmetrics = compute_metrics(fdf["rank"].tolist())
            f_lo, f_hi = bootstrap_ac1_ci(fdf)
            summary_rows.append(
                {
                    "method": method,
                    "scope": f"fault:{fault}",
                    "n": len(fdf),
                    **fmetrics,
                    "AC@1_ci95_lo": f_lo,
                    "AC@1_ci95_hi": f_hi,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    out_csv = results_dir / out_name
    summary_df.to_csv(out_csv, index=False, float_format="%.4f")

    overall_df = summary_df[summary_df["scope"] == "overall"]
    print(overall_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved summary to {out_csv}")


def main() -> None:
    for prefix, out_name in [
        ("re2ss_", "baselines_re2ss.csv"),
        ("re2tt_", "baselines_re2tt.csv"),
    ]:
        run_system(prefix, out_name)


if __name__ == "__main__":
    main()
