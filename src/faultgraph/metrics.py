"""Root-cause localisation evaluation metrics."""

from collections.abc import Sequence


def rank_of_true_service(ranked_services: Sequence[str], true_service: str) -> int:
    """Return 1-based rank of true_service in ranked_services."""
    return list(ranked_services).index(true_service) + 1


def ac_at_k(ranks: Sequence[int], k: int) -> float:
    """Fraction of cases where true service is within top-k."""
    return sum(1 for r in ranks if r <= k) / len(ranks)


def avg_at_5(ranks: Sequence[int]) -> float:
    """Mean of AC@1 through AC@5."""
    return sum(ac_at_k(ranks, k) for k in range(1, 6)) / 5.0


def mrr(ranks: Sequence[int]) -> float:
    """Mean reciprocal rank."""
    return sum(1.0 / r for r in ranks) / len(ranks)


def compute_metrics(ranks: Sequence[int]) -> dict[str, float]:
    """Compute AC@1, AC@3, Avg@5, and MRR."""
    return {
        "AC@1": ac_at_k(ranks, 1),
        "AC@3": ac_at_k(ranks, 3),
        "Avg@5": avg_at_5(ranks),
        "MRR": mrr(ranks),
    }
