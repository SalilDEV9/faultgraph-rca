"""Tests for loader, baselines, and metrics on a small synthetic case."""

import dataclasses
from pathlib import Path
import numpy as np
import pandas as pd

from faultgraph.data.loader import CaseData, load_case
from faultgraph.metrics import ac_at_k, avg_at_5, compute_metrics, mrr, rank_of_true_service
from faultgraph.models.baselines import (
    baro_official,
    compute_type_iqr_floors,
    n_sigma_eps,
    n_sigma_typefloor,
    n_sigma_unitfloor,
    random_ranking,
)


def _make_synthetic_case(tmp_path: Path) -> Path:
    case_dir = tmp_path / "re2ob_svcB_cpu_1"
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("100\n", encoding="utf-8")

    times = np.arange(90, 110)  # 10 pre (<100), 10 post (>=100)
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "time": times,
            "svcA_cpu": rng.normal(10.0, 0.5, size=len(times)),
            "svcB_cpu": np.concatenate([rng.normal(10.0, 0.5, 10), rng.normal(50.0, 0.5, 10)]),
            "svcC_cpu": np.ones(len(times)) * 5.0,  # zero IQR -> tests IQR floor
            "frontend-external_workload": np.ones(len(times)) * 100.0,  # should be dropped
        }
    )
    df.to_parquet(case_dir / "metrics.parquet", index=False)
    return case_dir


def test_loader_drops_frontend_external_and_isolates_labels(tmp_path: Path) -> None:
    case_dir = _make_synthetic_case(tmp_path)
    data, label = load_case(case_dir)

    assert label.service == "svcB"
    assert label.fault == "cpu"
    assert label.rep == 1
    assert data.services == ["svcA", "svcB", "svcC"]
    assert "frontend-external" not in data.services

    field_names = {f.name for f in dataclasses.fields(CaseData)}
    assert "service" not in field_names
    assert "fault" not in field_names
    assert "case_id" not in field_names


def test_n_sigma_scorer_ranks_faulted_service_first(tmp_path: Path) -> None:
    case_dir = _make_synthetic_case(tmp_path)
    data, label = load_case(case_dir)

    ranked = n_sigma_eps(data)
    assert ranked[0] == label.service
    assert set(ranked) == {"svcA", "svcB", "svcC"}


def test_constant_metric_tiny_step_does_not_outrank_real_fault(tmp_path: Path) -> None:
    case_dir = tmp_path / "re2ob_svcB_cpu_1"
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("100\n", encoding="utf-8")

    times = np.arange(90, 110)
    # svcA has constant pre-injection cpu=5.0 and a tiny 0.01 step after injection.
    # svcB has normal pre-injection cpu oscillating around 10.0 (IQR ~ 1.0) and jumps to 50.0.
    df = pd.DataFrame(
        {
            "time": times,
            "svcA_cpu": np.concatenate([np.full(10, 5.0), np.full(10, 5.01)]),
            "svcB_cpu": np.concatenate([np.tile([9.5, 10.5], 5), np.full(10, 50.0)]),
        }
    )
    df.to_parquet(case_dir / "metrics.parquet", index=False)
    data, label = load_case(case_dir)

    # n_sigma_eps is fooled by the 1e-6 floor (0.01 / 1e-6 = 10000 > 40)
    assert n_sigma_eps(data)[0] == "svcA"
    # n_sigma_unitfloor (iqr=1.0) and n_sigma_typefloor both rank the real fault first
    assert n_sigma_unitfloor(data)[0] == label.service
    floors, fallback_types = compute_type_iqr_floors([data])
    assert fallback_types == []
    assert n_sigma_typefloor(data, floors)[0] == label.service


def test_typefloor_fallback_when_all_iqr_zero(tmp_path: Path) -> None:
    case_dir = tmp_path / "re2ob_svcB_loss_1"
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("100\n", encoding="utf-8")

    times = np.arange(90, 110)
    df = pd.DataFrame(
        {
            "time": times,
            "svcA_error": np.zeros(len(times)),
            "svcB_error": np.concatenate([np.zeros(10), np.full(10, 5.0)]),
        }
    )
    df.to_parquet(case_dir / "metrics.parquet", index=False)
    data, label = load_case(case_dir)

    floors, fallback_types = compute_type_iqr_floors([data])
    assert fallback_types == ["error"]
    assert floors["error"] == 1.0
    assert n_sigma_typefloor(data, floors)[0] == label.service


def test_random_ranking_returns_all_services(tmp_path: Path) -> None:
    case_dir = _make_synthetic_case(tmp_path)
    data, _ = load_case(case_dir)

    ranked = random_ranking(data, np.random.default_rng(0))
    assert len(ranked) == 3
    assert set(ranked) == {"svcA", "svcB", "svcC"}


def test_metrics_calculations() -> None:
    ranks = [1, 2, 5]
    assert rank_of_true_service(["a", "b", "c"], "b") == 2
    assert ac_at_k(ranks, 1) == 1 / 3
    assert ac_at_k(ranks, 3) == 2 / 3
    # AC@1..5 = [1/3, 2/3, 2/3, 2/3, 1.0] -> mean = 10/15 = 2/3
    assert abs(avg_at_5(ranks) - (10 / 15)) < 1e-9
    assert abs(mrr(ranks) - ((1.0 + 0.5 + 0.2) / 3.0)) < 1e-9
    summary = compute_metrics(ranks)
    assert set(summary.keys()) == {"AC@1", "AC@3", "Avg@5", "MRR"}
