"""GraphSAGE mean aggregation in PyTorch for temporal directed graphs.

Adapted from the original TensorFlow 1 GraphSAGE `aggregators.py` (Hamilton,
Ying & Leskovec, 2017). We preserve the mean-neighbor + self-feature principle.

Direction modes:
  - 'inout': separate mean of followers (incoming) and followed users (outgoing).
    This is an explicit directed extension to the original GraphSAGE mean model.
  - 'undirected': mean of the UNIQUE union of in/out neighbors.

This first implementation aggregates ALL observed neighbors via sparse matrices.
It does NOT implement GraphSAGE's stochastic neighbor sampling yet. The
neighbor graph must include only edges legitimately observed at the time used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Direction = Literal["inout", "undirected"]


@dataclass(frozen=True)
class MeanNeighborhoods:
    """Row-normalized sparse adjacency matrices, shared by GraphSAGE layers.

    incoming[v, u] = 1/in_degree(v) for an edge u -> v.
    outgoing[u, v] = 1/out_degree(u) for an edge u -> v.
    An isolated vertex produces all-zero neighbor averages.
    """

    direction: Direction
    num_nodes: int
    incoming: Tensor | None = None
    outgoing: Tensor | None = None
    undirected: Tensor | None = None

    def aggregate(self, features: Tensor) -> tuple[Tensor, ...]:
        """Return the mean neighbor features in the configured edge directions."""
        if features.ndim != 2 or features.shape[0] != self.num_nodes:
            raise ValueError("Shape feature incompatible con l'adiacenza")
        if self.direction == "inout":
            if self.incoming is None or self.outgoing is None:
                raise ValueError("Adiacenze entranti/uscenti non inizializzate")
            matrices = (self.incoming, self.outgoing)
        elif self.direction == "undirected":
            if self.undirected is None:
                raise ValueError("Adiacenza non orientata non inizializzata")
            matrices = (self.undirected,)
        else:
            raise ValueError(f"Modalita' non riconosciuta: {self.direction}")
        for matrix in matrices:
            if matrix.device != features.device or matrix.dtype != features.dtype:
                raise ValueError("Features e adiacenze devono avere device e dtype coincidenti")
        return tuple(torch.sparse.mm(a, features) for a in matrices)


def _unique_sparse_indices(row: Tensor, col: Tensor, n: int, device: torch.device) -> Tensor:
    """Deduplicate oriented pairs; indexes are rows receiving neighbor messages."""
    if row.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    indices = torch.stack((row, col), dim=0).to(device=device)
    ones = torch.ones(indices.shape[1], dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(
        indices, ones, (n, n), device=device, check_invariants=True
    ).coalesce().indices()


def _row_mean_matrix(indices: Tensor, n: int, device: torch.device) -> Tensor:
    """Sparse A such that (A @ X)[v] is the mean of X over neighbors of v."""
    rows = indices[0]
    degree = torch.bincount(rows, minlength=n).to(dtype=torch.float32)
    weights = degree.clamp_min(1.0)[rows].reciprocal()
    return torch.sparse_coo_tensor(
        indices, weights, (n, n), dtype=torch.float32, device=device,
        check_invariants=True,
    ).coalesce()


def build_mean_neighborhoods(
    edge_index: Tensor,
    num_nodes: int,
    *,
    direction: Direction = "inout",
    device: torch.device | str = "cpu",
) -> MeanNeighborhoods:
    """Build neighborhoods from a directed edge list of node INDICES.

    Args:
        edge_index: int64 tensor [2, E], edge_index[0] -> edge_index[1].
        num_nodes: includes zero-degree nodes.
        direction: inout (directed extension) or undirected (GraphSAGE-like).
        device: PyTorch device for sparse adjacency.

    Does not access targets/ground truth; pass *only* observed edges.
    Duplicates are removed. Self-loops are rejected, to retain a distinct
    self-feature path and avoid accidental double-counting.
    """
    if num_nodes < 1:
        raise ValueError("num_nodes deve essere positivo")
    if direction not in ("inout", "undirected"):
        raise ValueError("direction deve essere 'inout' o 'undirected'")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
        raise ValueError("edge_index deve essere un LongTensor [2, E]")
    dev = torch.device(device)
    edges = edge_index.to(device=dev)
    if edges.numel():
        if bool(((edges < 0) | (edges >= num_nodes)).any().item()):
            raise ValueError("edge_index contiene indici fuori intervallo")
        if bool((edges[0] == edges[1]).any().item()):
            raise ValueError("Self-loop nel grafo: escluderli prima dell'aggregazione")

    src, dst = edges[0], edges[1]
    if direction == "inout":
        incoming = _row_mean_matrix(_unique_sparse_indices(dst, src, num_nodes, dev), num_nodes, dev)
        outgoing = _row_mean_matrix(_unique_sparse_indices(src, dst, num_nodes, dev), num_nodes, dev)
        return MeanNeighborhoods(
            direction=direction, num_nodes=num_nodes,
            incoming=incoming, outgoing=outgoing,
        )

    neighbors = _unique_sparse_indices(
        torch.cat((src, dst)), torch.cat((dst, src)), num_nodes, dev
    )
    return MeanNeighborhoods(
        direction=direction, num_nodes=num_nodes,
        undirected=_row_mean_matrix(neighbors, num_nodes, dev),
    )


class MeanAggregator(nn.Module):
    """Mean aggregator for a single GraphSAGE layer.

    Canonical mean: W [self || mean(neighbors)] followed by ReLU and optional
    L2 normalization (Algorithm 1). The 'inout' variant concatenates
    [self || mean(in) || mean(out)] instead of treating directions as identical.
    This matches the linear self/neigh projection of the legacy mean aggregator
    (with concat=False) up to reparameterization of the weights.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        direction: Direction = "inout",
        dropout: float = 0.1,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if input_dim < 1 or output_dim < 1:
            raise ValueError("input_dim e output_dim devono essere positivi")
        if direction not in ("inout", "undirected"):
            raise ValueError("direction deve essere 'inout' o 'undirected'")
        if not (0 <= dropout < 1):
            raise ValueError("dropout deve essere in [0, 1)")
        self.direction = direction
        self.normalize = normalize
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(input_dim * (3 if direction == "inout" else 2), output_dim)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features: Tensor, neighborhoods: MeanNeighborhoods) -> Tensor:
        """Apply dropout, concatenate self and neighbor means, then project and normalize."""
        if neighborhoods.direction != self.direction:
            raise ValueError("Modalita' dell'aggregatore diversa da quella del grafo")
        features = self.dropout(features)
        inputs = (features, *neighborhoods.aggregate(features))
        result = F.relu(self.linear(torch.cat(inputs, dim=-1)))
        return F.normalize(result, p=2, dim=-1) if self.normalize else result
