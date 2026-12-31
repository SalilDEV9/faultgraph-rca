"""Run all baseline methods under the 'rcaeval' protocol (added after frozen protocol)."""

from pathlib import Path
import numpy as np
import pandas as pd

from faultgraph.data.loader import load_all_cases, prepare_rcaeval
from faultgraph.metrics import compute_metrics, rank_of_true_service
from faultgraph.models.baselines import (
    baro_official,
    compute_type_iqr_floors,
    n_sigma_eps,
    n_sigma_typefloor,
    n_sigma_unitfloor,
    random_ranking,
)
from scripts.run_baselines import bootstrap_ac1_ci, evaluate_method


def paired_bootstrap_diff_ac1(
    df_a: pd.DataFrame, df_b: pd.DataFrame, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Paired 30-group bootstrap 95% CI for AC@1(df_a) - AC@1(df_b)."""
    merged = df_a[["case_id", "service", "fault", "rank"]].merge(
        df_b[["case_id", "rank"]], on="case_id", suffixes=("_a", "_b")
    )
    groups = [
        (gdf["rank_a"].to_numpy() == 1).astype(float) - (gdf["rank_b"].to_numpy() == 1).astype(float)
        for _, gdf in merged.groupby(["service", "fault"])
    ]
    n_groups = len(groups)
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n_groups, size=n_groups)
        sampled = np.concatenate([groups[j] for j in idx])
        boot_vals[i] = float(sampled.mean())
    diff_mean = float(np.concatenate(groups).mean())
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return diff_mean, float(lo), float(hi)


def run_system(prefix: str, out_name: str) -> None:
    data_dir = Path("data")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_cases = load_all_cases(data_dir, prefix=prefix)
    cases = [(prepare_rcaeval(d, prefix), l) for d, l in raw_cases]
    print(f"\n=== rcaeval protocol: {prefix} ===")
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

    df_tf = raw_df[raw_df["method_group"] == "n_sigma_typefloor"]
    df_baro = raw_df[raw_df["method_group"] == "baro_official"]
    diff, d_lo, d_hi = paired_bootstrap_diff_ac1(df_tf, df_baro)
    print(
        f"Paired AC@1 diff (n_sigma_typefloor - baro_official): "
        f"{diff:+.4f} (95% CI: [{d_lo:+.4f}, {d_hi:+.4f}])"
    )
    print(f"Saved summary to {out_csv}")


def main() -> None:
    for prefix, out_name in [
        ("re2ob_", "baselines_rcaeval_re2ob.csv"),
        ("re2ss_", "baselines_rcaeval_re2ss.csv"),
        ("re2tt_", "baselines_rcaeval_re2tt.csv"),
    ]:
        run_system(prefix, out_name)


if __name__ == "__main__":
    main()
