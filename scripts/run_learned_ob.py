"""Train and evaluate MLP, MLP+mean, GCN, GAT, and ablations on RE2-OB (5 folds x 5 seeds)."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from faultgraph.data.features import extract_case_features
from faultgraph.data.loader import load_all_cases
from faultgraph.data.splits import make_grouped_folds
from faultgraph.graph.builder import (
    build_fold_graph,
    degree_preserving_random_graph,
    no_edges_graph,
)
from faultgraph.metrics import compute_metrics, rank_of_true_service
from faultgraph.models.baselines import compute_type_iqr_floors, n_sigma_typefloor
from faultgraph.models.gnn import build_model
from scripts.run_baselines import bootstrap_ac1_ci
from scripts.run_baselines_rcaeval import paired_bootstrap_diff_ac1


def train_one_fold(
    model_name: str,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    adj_train: torch.Tensor,
    x_test: torch.Tensor,
    adj_test: torch.Tensor,
    seed: int,
    lr: float = 5e-3,
    epochs: int = 80,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(model_name, in_dim=x_train.shape[-1], hidden_dim=32, dropout=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x_train, adj_train)
        loss = F.cross_entropy(logits, y_train)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        test_logits = model(x_test, adj_test)
    return test_logits.cpu().numpy()


def main() -> None:
    data_dir = Path("data")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    cases = load_all_cases(data_dir, prefix="re2ob_")
    labels = [l for _, l in cases]
    services = cases[0][0].services
    svc_to_idx = {s: i for i, s in enumerate(services)}
    folds = make_grouped_folds(labels, n_folds=5)

    # Precompute per-fold graphs & type floors (training folds only!)
    fold_data = []
    for f_idx, (train_idx, test_idx) in enumerate(folds):
        train_cases = [cases[i][0] for i in train_idx]
        train_dirs = [data_dir / cases[i][1].case_id for i in train_idx]
        train_inj = [cases[i][0].inject_time for i in train_idx]

        floors, _ = compute_type_iqr_floors(train_cases)
        adj_np, labeled_edges = build_fold_graph(train_dirs, train_inj, services, add_cart_redis=True)
        if f_idx == 0:
            print(f"\nFold 0 graph edges ({len(labeled_edges)}):")
            for u, v, src in labeled_edges:
                print(f"  {u} -- {v} [{src}]")

        x_all_full = np.stack([extract_case_features(c, floors, True, services=services) for c, _ in cases])
        x_all_nomiss = np.stack([extract_case_features(c, floors, False, services=services) for c, _ in cases])
        y_all = np.array([svc_to_idx[l.service] for l in labels], dtype=np.int64)

        fold_data.append(
            {
                "train_idx": train_idx,
                "test_idx": test_idx,
                "floors": floors,
                "adj": adj_np,
                "x_full": x_all_full,
                "x_nomiss": x_all_nomiss,
                "y_all": y_all,
            }
        )

    # Baseline: n_sigma_typefloor using training-fold floors
    baseline_records = []
    for fd in fold_data:
        for i in fd["test_idx"]:
            ranked = n_sigma_typefloor(cases[i][0], fd["floors"], floor_scale=1.0)
            baseline_records.append(
                {
                    "method": "n_sigma_typefloor",
                    "case_id": labels[i].case_id,
                    "service": labels[i].service,
                    "fault": labels[i].fault,
                    "rep": labels[i].rep,
                    "rank": rank_of_true_service(ranked, labels[i].service),
                }
            )
    df_base = pd.DataFrame(baseline_records)

    configs = [
        ("mlp", "mlp", "full", "real"),
        ("mlp_mean", "mlp_mean", "full", "real"),
        ("gcn", "gcn", "full", "real"),
        ("gat", "gat", "full", "real"),
        ("gcn_no_edges", "gcn", "full", "none"),
        ("gat_no_edges", "gat", "full", "none"),
        ("gcn_rand_deg", "gcn", "full", "rand"),
        ("gat_rand_deg", "gat", "full", "rand"),
        ("mlp_no_missing", "mlp", "nomiss", "real"),
        ("gcn_no_missing", "gcn", "nomiss", "real"),
        ("gat_no_missing", "gat", "nomiss", "real"),
    ]

    all_records = list(baseline_records)
    for cfg_name, arch, feat_key, graph_mode in configs:
        for seed in range(5):
            for f_idx, fd in enumerate(fold_data):
                x_src = fd["x_full"] if feat_key == "full" else fd["x_nomiss"]
                if graph_mode == "real":
                    adj_np = fd["adj"]
                elif graph_mode == "none":
                    adj_np = no_edges_graph(len(services))
                else:
                    adj_np = degree_preserving_random_graph(fd["adj"], seed=seed * 10 + f_idx)

                tr, te = fd["train_idx"], fd["test_idx"]
                x_tr = torch.tensor(x_src[tr])
                y_tr = torch.tensor(fd["y_all"][tr])
                x_te = torch.tensor(x_src[te])
                adj_t = torch.tensor(adj_np)

                logits_te = train_one_fold(arch, x_tr, y_tr, adj_t, x_te, adj_t, seed=seed)
                for row_i, case_idx in enumerate(te):
                    scores = logits_te[row_i]
                    order = sorted(range(len(services)), key=lambda s: (-float(scores[s]), services[s]))
                    ranked = [services[s] for s in order]
                    all_records.append(
                        {
                            "method": cfg_name,
                            "seed": seed,
                            "case_id": labels[case_idx].case_id,
                            "service": labels[case_idx].service,
                            "fault": labels[case_idx].fault,
                            "rep": labels[case_idx].rep,
                            "rank": rank_of_true_service(ranked, labels[case_idx].service),
                        }
                    )

    raw_df = pd.DataFrame(all_records)
    summary_rows = []
    for method, mdf in raw_df.groupby("method", sort=False):
        overall = compute_metrics(mdf["rank"].tolist())
        ci_lo, ci_hi = bootstrap_ac1_ci(mdf)
        if method == "n_sigma_typefloor":
            diff, d_lo, d_hi = 0.0, 0.0, 0.0
        else:
            # Average paired diff across seeds
            diffs = []
            for s in range(5):
                sdf = mdf[mdf["seed"] == s]
                d, _, _ = paired_bootstrap_diff_ac1(sdf, df_base)
                diffs.append(d)
            diff = float(np.mean(diffs))
            _, d_lo, d_hi = paired_bootstrap_diff_ac1(mdf[mdf["seed"] == 0], df_base)

        summary_rows.append(
            {
                "method": method,
                "n": len(mdf),
                **overall,
                "AC@1_ci95_lo": ci_lo,
                "AC@1_ci95_hi": ci_hi,
                "diff_vs_typefloor": diff,
                "diff_ci95_lo": d_lo,
                "diff_ci95_hi": d_hi,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    out_csv = results_dir / "learned_re2ob.csv"
    summary_df.to_csv(out_csv, index=False, float_format="%.4f")
    print("\n=== Learned Models & Ablations (RE2-OB, 5 folds x 5 seeds) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
