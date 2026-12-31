"""Shared-weight neural models for root-cause localisation: MLP, MLP+mean, GCN, GAT."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Per-service 2-layer MLP with shared weights across services."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPMean(nn.Module):
    """Per-service MLP with system-wide mean of service embeddings concatenated."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        h = self.enc(x)  # (..., N, H)
        h_mean = h.mean(dim=-2, keepdim=True).expand_as(h)
        return self.head(torch.cat([h, h_mean], dim=-1)).squeeze(-1)


class GCNLayer(nn.Module):
    """Single GCN layer: H' = D~^{-1/2} A~ D~^{-1/2} H W."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return adj_norm @ self.linear(x)


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """Compute D~^{-1/2} (A + I) D~^{-1/2}."""
    n = adj.shape[-1]
    a_tilde = adj + torch.eye(n, device=adj.device, dtype=adj.dtype)
    deg = a_tilde.sum(dim=-1)
    deg_inv_sqrt = torch.pow(deg.clamp(min=1e-12), -0.5)
    return deg_inv_sqrt.unsqueeze(-1) * a_tilde * deg_inv_sqrt.unsqueeze(-2)


class GCN(nn.Module):
    """2-layer GCN with shared weights across services."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GCNLayer(in_dim, hidden_dim)
        self.conv2 = GCNLayer(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a_norm = normalize_adj(adj)
        h = F.relu(self.conv1(x, a_norm))
        h = self.dropout(h)
        h = F.relu(self.conv2(h, a_norm))
        h = self.dropout(h)
        return self.head(h).squeeze(-1)


class GATLayer(nn.Module):
    """Single-head GAT layer over neighbours (with self-loops)."""

    def __init__(self, in_dim: int, out_dim: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(out_dim, 1))
        self.attn_dst = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)  # (..., N, out_dim)
        e_src = (h @ self.attn_src).squeeze(-1)  # (..., N)
        e_dst = (h @ self.attn_dst).squeeze(-1)  # (..., N)
        e = self.leaky_relu(e_src.unsqueeze(-1) + e_dst.unsqueeze(-2))  # (..., N, N)

        n = adj.shape[-1]
        mask = (adj + torch.eye(n, device=adj.device, dtype=adj.dtype)) > 0
        e = e.masked_fill(~mask, float("-inf"))
        alpha = F.softmax(e, dim=-1)
        return alpha @ h


class GAT(nn.Module):
    """2-layer GAT with shared weights across services."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GATLayer(in_dim, hidden_dim)
        self.conv2 = GATLayer(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.conv1(x, adj))
        h = self.dropout(h)
        h = F.elu(self.conv2(h, adj))
        h = self.dropout(h)
        return self.head(h).squeeze(-1)


def build_model(name: str, in_dim: int, hidden_dim: int = 32, dropout: float = 0.2) -> nn.Module:
    if name == "mlp":
        return MLP(in_dim, hidden_dim, dropout)
    if name == "mlp_mean":
        return MLPMean(in_dim, hidden_dim, dropout)
    if name == "gcn":
        return GCN(in_dim, hidden_dim, dropout)
    if name == "gat":
        return GAT(in_dim, hidden_dim, dropout)
    raise ValueError(f"Unknown model: {name}")
