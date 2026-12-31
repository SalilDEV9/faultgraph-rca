"""Leakage, split, and model sanity tests on synthetic data."""

import numpy as np
import pandas as pd
import torch

from faultgraph.data.features import extract_case_features
from faultgraph.data.loader import CaseData, CaseLabel
from faultgraph.data.splits import make_grouped_folds
from faultgraph.graph.builder import degree_preserving_random_graph, no_edges_graph
from faultgraph.models.baselines import compute_type_iqr_floors
from faultgraph.models.gnn import build_model


def _make_synthetic_dataset(n_services: int = 5, n_faults: int = 2, n_reps: int = 3):
    services = [f"svc{i}" for i in range(n_services)]
    faults = [f"fault{j}" for j in range(n_faults)]
    cases: list[tuple[CaseData, CaseLabel]] = []
    rng = np.random.default_rng(0)
    times = pd.Series(np.arange(90, 110))
    for svc in services:
        for fault in faults:
            for rep in range(1, n_reps + 1):
                m_by_svc = {}
                for s in services:
                    vals = rng.normal(10.0, 0.5, size=20)
                    if s == svc:
                        vals[10:] += 20.0
                    m_by_svc[s] = pd.DataFrame({"cpu": vals})
                cases.append(
                    (
                        CaseData(
                            time=times,
                            inject_time=100,
                            services=services,
                            metrics_by_service=m_by_svc,
                        ),
                        CaseLabel(case_id=f"re2ob_{svc}_{fault}_{rep}", service=svc, fault=fault, rep=rep),
                    )
                )
    return cases


def test_grouped_folds_have_no_group_overlap() -> None:
    cases = _make_synthetic_dataset()
    labels = [l for _, l in cases]
    folds = make_grouped_folds(labels, n_folds=5)
    assert len(folds) == 5

    all_test = []
    for train_idx, test_idx in folds:
        assert set(train_idx).isdisjoint(set(test_idx))
        train_groups = {(labels[i].service, labels[i].fault) for i in train_idx}
        test_groups = {(labels[i].service, labels[i].fault) for i in test_idx}
        assert train_groups.isdisjoint(test_groups)
        all_test.extend(test_idx)
    assert sorted(all_test) == list(range(len(labels)))


def test_floors_do_not_use_test_data() -> None:
    cases = _make_synthetic_dataset()
    train_cases = [d for d, _ in cases[:15]]
    test_case = cases[15][0]
    # Corrupt test_case with huge pre-injection IQR; train floors must be unaffected
    test_case.metrics_by_service["svc0"].loc[:9, "cpu"] = np.linspace(0, 1e6, 10)
    floors_without_test, _ = compute_type_iqr_floors(train_cases)
    floors_with_test, _ = compute_type_iqr_floors(train_cases + [test_case])
    assert floors_without_test["cpu"] != floors_with_test["cpu"]


def test_models_are_permutation_equivariant_and_ignore_service_ids() -> None:
    cases = _make_synthetic_dataset()
    floors, _ = compute_type_iqr_floors([d for d, _ in cases])
    x = torch.tensor(extract_case_features(cases[0][0], floors)).unsqueeze(0)  # (1, N, F)
    adj = torch.eye(x.shape[1])

    perm = torch.tensor([2, 0, 4, 1, 3])
    x_perm = x[:, perm, :]
    adj_perm = adj[perm][:, perm]

    for name in ["mlp", "mlp_mean", "gcn", "gat"]:
        model = build_model(name, in_dim=x.shape[-1], hidden_dim=16, dropout=0.0)
        model.eval()
        with torch.no_grad():
            out = model(x, adj)
            out_perm = model(x_perm, adj_perm)
        assert torch.allclose(out[:, perm], out_perm, atol=1e-5)


def test_graph_ablations_preserve_properties() -> None:
    adj = np.array(
        [
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 1, 0],
        ],
        dtype=np.float32,
    )
    rand_adj = degree_preserving_random_graph(adj, seed=0)
    assert np.array_equal(adj.sum(axis=1), rand_adj.sum(axis=1))
    assert np.all(np.diag(rand_adj) == 0)
    assert no_edges_graph(4).sum() == 0
