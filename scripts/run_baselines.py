"""Run metric-only baselines on all 90 RE2-OB cases and save results to results/."""

from pathlib import Path
import numpy as np
import pandas as pd

from faultgraph.data.loader import load_all_cases
from faultgraph.metrics import compute_metrics, rank_of_true_service
from faultgraph.models.baselines import n_sigma_scorer, random_ranking


def evaluate_method(
    cases: list,
    scorer_fn,
    method_name: str,
) -> list[dict]:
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


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, mdf in df.groupby("method", sort=False):
        overall = compute_metrics(mdf["rank"].tolist())
        rows.append({"method": method, "scope": "overall", "n": len(mdf), **overall})
        for fault, fdf in sorted(mdf.groupby("fault")):
            fmetrics = compute_metrics(fdf["rank"].tolist())
            rows.append({"method": method, "scope": f"fault:{fault}", "n": len(fdf), **fmetrics})
    return pd.DataFrame(rows)


def main() -> None:
    data_dir = Path("data")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    cases = load_all_cases(data_dir)
    print(f"Loaded {len(cases)} cases; services per case = {len(cases[0][0].services)}")

    all_records = []
    # Random baseline (5 seeds)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        all_records.extend(
            evaluate_method(cases, lambda d, r=rng: random_ranking(d, r), f"random_seed{seed}")
        )

    # N-sigma baseline
    all_records.extend(evaluate_method(cases, n_sigma_scorer, "n_sigma"))

    raw_df = pd.DataFrame(all_records)
    # Collapse random seeds into a single 'random' row for summary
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
