"""5-fold grouped cross-validation splits by (service, fault)."""

from faultgraph.data.loader import CaseLabel


def make_grouped_folds(
    labels: list[CaseLabel], n_folds: int = 5
) -> list[tuple[list[int], list[int]]]:
    """Split indices into `n_folds` grouped by (service, fault), balanced by fault type."""
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, lbl in enumerate(labels):
        groups.setdefault((lbl.service, lbl.fault), []).append(idx)

    # Sort groups by (fault, service) so round-robin assignment balances fault types
    sorted_keys = sorted(groups.keys(), key=lambda k: (k[1], k[0]))
    fold_test_indices: list[list[int]] = [[] for _ in range(n_folds)]
    for g_idx, key in enumerate(sorted_keys):
        fold_test_indices[g_idx % n_folds].extend(groups[key])

    all_indices = set(range(len(labels)))
    folds: list[tuple[list[int], list[int]]] = []
    for f in range(n_folds):
        test_idx = sorted(fold_test_indices[f])
        train_idx = sorted(all_indices - set(test_idx))
        folds.append((train_idx, test_idx))
    return folds
