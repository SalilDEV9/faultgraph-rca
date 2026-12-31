"""Build undirected service call graphs from pre-injection training traces."""

from pathlib import Path
import numpy as np
import pandas as pd

SERVICE_NAME_MAP = {"frontendservice": "frontend"}
OP_CALLEE_MAP = {
    "AdService/": "adservice",
    "CartService/": "cartservice",
    "ShippingService/": "shippingservice",
}


def _norm_svc(name: str) -> str:
    return SERVICE_NAME_MAP.get(name, name)


def extract_pre_injection_edges(
    traces_path: Path, inject_time: int, valid_services: set[str]
) -> set[tuple[str, str]]:
    """Extract undirected (u, v) edges from pre-injection spans of one case."""
    df = pd.read_parquet(
        traces_path,
        columns=["startTimeMillis", "spanID", "parentSpanID", "serviceName", "operationName"],
    )
    t_ms = pd.to_numeric(df["startTimeMillis"], errors="coerce")
    pre = df[t_ms < inject_time * 1000]

    edges: set[tuple[str, str]] = set()
    # 1. parentSpanID -> spanID
    span_to_svc = pre[["spanID", "serviceName"]].drop_duplicates("spanID")
    merged = pre.merge(
        span_to_svc.rename(columns={"spanID": "parentSpanID", "serviceName": "parentService"}),
        on="parentSpanID",
        how="inner",
    )
    for u_raw, v_raw in zip(merged["parentService"], merged["serviceName"]):
        u, v = _norm_svc(str(u_raw)), _norm_svc(str(v_raw))
        if u != v and u in valid_services and v in valid_services:
            edges.add((min(u, v), max(u, v)))

    # 2. Client-side operationName calls (AdService/, CartService/, ShippingService/)
    ops = pre["operationName"].fillna("").astype(str)
    svcs = pre["serviceName"].astype(str)
    for op_substr, callee in OP_CALLEE_MAP.items():
        if callee not in valid_services:
            continue
        callers = svcs[ops.str.contains(op_substr, regex=False)].unique()
        for c_raw in callers:
            u = _norm_svc(c_raw)
            if u != callee and u in valid_services:
                edges.add((min(u, callee), max(u, callee)))

    return edges


def build_fold_graph(
    train_case_dirs: list[Path],
    inject_times: list[int],
    services: list[str],
    add_cart_redis: bool = True,
) -> tuple[np.ndarray, list[tuple[str, str, str]]]:
    """Build an N x N undirected adjacency matrix (without self-loops) from training traces.

    Returns (adj, labeled_edges) where labeled_edges is a list of (u, v, source).
    """
    valid = set(services)
    svc_to_idx = {s: i for i, s in enumerate(services)}
    trace_edges: set[tuple[str, str]] = set()

    for cdir, inj in zip(train_case_dirs, inject_times):
        tpath = cdir / "traces.parquet"
        if tpath.exists():
            trace_edges |= extract_pre_injection_edges(tpath, inj, valid)

    labeled_edges: list[tuple[str, str, str]] = [
        (u, v, "trace") for u, v in sorted(trace_edges)
    ]
    if add_cart_redis and "cartservice" in valid and "redis" in valid:
        pair = (min("cartservice", "redis"), max("cartservice", "redis"))
        if pair not in trace_edges:
            labeled_edges.append((pair[0], pair[1], "manual:cart-redis"))

    n = len(services)
    adj = np.zeros((n, n), dtype=np.float32)
    for u, v, _ in labeled_edges:
        i, j = svc_to_idx[u], svc_to_idx[v]
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    return adj, labeled_edges


def no_edges_graph(n: int) -> np.ndarray:
    """Return an N x N zero adjacency matrix (self-loops added by GCN/GAT)."""
    return np.zeros((n, n), dtype=np.float32)


def degree_preserving_random_graph(adj: np.ndarray, seed: int = 0) -> np.ndarray:
    """Generate a simple undirected random graph with the same degree sequence via edge swaps."""
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if adj[i, j] > 0]
    if len(edges) < 2:
        return adj.copy()

    edge_set = set(edges)
    for _ in range(20 * len(edges)):
        idx1, idx2 = rng.choice(len(edges), size=2, replace=False)
        u, v = edges[idx1]
        x, y = edges[idx2]
        if rng.random() < 0.5:
            x, y = y, x
        if len({u, v, x, y}) < 4:
            continue
        e1 = (min(u, x), max(u, x))
        e2 = (min(v, y), max(v, y))
        if e1 in edge_set or e2 in edge_set:
            continue
        edge_set.remove((min(u, v), max(u, v)))
        edge_set.remove((min(x, y), max(x, y)))
        edge_set.add(e1)
        edge_set.add(e2)
        edges[idx1] = e1
        edges[idx2] = e2

    out = np.zeros((n, n), dtype=np.float32)
    for i, j in edge_set:
        out[i, j] = 1.0
        out[j, i] = 1.0
    return out
