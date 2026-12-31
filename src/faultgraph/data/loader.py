"""Loader for RCAEval RE2-OB metric cases."""

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

DROPPED_SERVICES = {"frontend-external"}


@dataclass(frozen=True)
class CaseLabel:
    """Ground-truth label parsed from the case directory name (never passed to models)."""

    case_id: str
    service: str
    fault: str
    rep: int


@dataclass(frozen=True)
class CaseData:
    """Metric time series and injection timestamp for a single case (no label fields)."""

    time: pd.Series
    inject_time: int
    services: list[str]
    metrics_by_service: dict[str, pd.DataFrame]


def parse_case_label(case_dir: Path) -> CaseLabel:
    """Parse re2<sys>_<service>_<fault>_<rep> into a CaseLabel."""
    parts = case_dir.name.split("_")
    if len(parts) != 4 or not parts[0].startswith("re2"):
        raise ValueError(f"Unexpected case directory name: {case_dir.name}")
    return CaseLabel(
        case_id=case_dir.name,
        service=parts[1],
        fault=parts[2],
        rep=int(parts[3]),
    )


def load_case(case_dir: Path) -> tuple[CaseData, CaseLabel]:
    """Load metrics.parquet and inject_time.txt, returning (CaseData, CaseLabel) separately."""
    label = parse_case_label(case_dir)
    inject_time = int((case_dir / "inject_time.txt").read_text(encoding="utf-8").strip())
    df = pd.read_parquet(case_dir / "metrics.parquet")

    if "time" not in df.columns:
        raise ValueError(f"Missing 'time' column in {case_dir / 'metrics.parquet'}")

    time_col = df["time"].astype("int64")
    grouped: dict[str, dict[str, pd.Series]] = {}

    for col in df.columns:
        if col == "time" or "_" not in col:
            continue
        service, metric = col.split("_", 1)
        if service in DROPPED_SERVICES:
            continue
        grouped.setdefault(service, {})[metric] = df[col]

    services = sorted(grouped.keys())
    metrics_by_service = {svc: pd.DataFrame(grouped[svc]) for svc in services}

    data = CaseData(
        time=time_col,
        inject_time=inject_time,
        services=services,
        metrics_by_service=metrics_by_service,
    )
    return data, label


def prepare_rcaeval(case: CaseData, prefix: str) -> CaseData:
    """Apply RCAEval main.py (9ed6454) data preparation:
    - 600s on each side of injection
    - drop latency-50 columns
    - for Train Ticket (re2tt_), keep only ts- services
    - forward-fill gaps, then fill remaining NaNs with 0
    """
    mask = ((case.time >= case.inject_time - 600) & (case.time <= case.inject_time + 600)).to_numpy()
    time_sub = case.time.loc[mask].reset_index(drop=True)

    services = [
        s for s in case.services
        if not (prefix == "re2tt_" and not s.startswith("ts-"))
    ]
    metrics_by_service: dict[str, pd.DataFrame] = {}
    for svc in services:
        df = case.metrics_by_service[svc].loc[mask].reset_index(drop=True)
        keep_cols = [c for c in df.columns if c != "latency-50"]
        df = df[keep_cols].ffill().fillna(0.0)
        metrics_by_service[svc] = df

    return CaseData(
        time=time_sub,
        inject_time=case.inject_time,
        services=services,
        metrics_by_service=metrics_by_service,
    )


def load_all_cases(data_dir: Path, prefix: str = "re2ob_") -> list[tuple[CaseData, CaseLabel]]:
    """Load all cases matching `prefix` sorted by case_id."""
    case_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir() and p.name.startswith(prefix))
    return [load_case(p) for p in case_dirs]
