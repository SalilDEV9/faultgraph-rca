"""Inspect a single downloaded RCAEval RE2 case."""

from pathlib import Path
import pandas as pd


def inspect_case(case_dir: Path) -> None:
    print(f"=== Case directory: {case_dir} ===")
    files = sorted(p.name for p in case_dir.iterdir() if p.is_file())
    print(f"Files: {files}")

    # 1. Injection time
    inject_file = case_dir / "inject_time.txt"
    inject_ts = int(inject_file.read_text(encoding="utf-8").strip())
    print(f"\n[inject_time.txt] raw={inject_ts}")

    # 2. Metrics
    metrics_df = pd.read_parquet(case_dir / "metrics.parquet")
    print(f"\n[metrics.parquet] shape={metrics_df.shape}")
    print(f"Columns ({len(metrics_df.columns)}): {list(metrics_df.columns)}")

    if "time" in metrics_df.columns:
        t = metrics_df["time"].astype("int64")
        t_min, t_max = int(t.min()), int(t.max())
        diffs = t.diff().dropna()
        print(
            f"Time range: {t_min} to {t_max} (duration={t_max - t_min}s, "
            f"rows={len(t)})"
        )
        print(f"Sampling interval value_counts:\n{diffs.value_counts().to_dict()}")
        print(
            f"Injection position: {inject_ts - t_min}s after start, "
            f"{t_max - inject_ts}s before end"
        )

    # Extract service names from metric columns (e.g., <service>_<metric> or similar)
    metric_cols = [c for c in metrics_df.columns if c != "time"]
    prefixes = sorted({c.split("_")[0] for c in metric_cols if "_" in c})
    print(f"Service prefixes in metric columns ({len(prefixes)}): {prefixes}")

    # 3. Traces
    traces_df = pd.read_parquet(case_dir / "traces.parquet")
    print(f"\n[traces.parquet] shape={traces_df.shape}")
    print(f"Columns ({len(traces_df.columns)}): {list(traces_df.columns)}")
    parent_cols = [c for c in traces_df.columns if "parent" in c.lower()]
    print(f"Parent span ID columns: {parent_cols if parent_cols else 'NONE'}")

    for col in ["serviceName", "service_name", "service", "process.serviceName"]:
        if col in traces_df.columns:
            svcs = sorted(traces_df[col].dropna().astype(str).unique().tolist())
            print(f"Services in traces['{col}'] ({len(svcs)}): {svcs}")

    # 4. Logs
    logs_df = pd.read_parquet(case_dir / "logs.parquet")
    print(f"\n[logs.parquet] shape={logs_df.shape}")
    print(f"Columns ({len(logs_df.columns)}): {list(logs_df.columns)}")


if __name__ == "__main__":
    inspect_case(Path("data/re2ob_checkoutservice_cpu_1"))
