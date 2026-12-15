"""Directed pair decoder for temporal GraphSAGE link prediction (PyTorch).

The original TF1 `BipartiteEdgePredLayer` uses a skip-gram/dot-product score.
A dot product is symmetric: score(u,v) == score(v,u). Here we deliberately
replace it with an ORDERED-pair MLP: score(u -> v) may differ from score(v -> u).

Returns LOGITS, to be used with torch.nn.BCEWithLogitsLoss; sigmoid is only
for presenting probabilities after training. No sampling or training here.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DirectedMLPDecoder(nn.Module):
    """MLP over [z_src, z_dst, |z_src-z_dst|, z_src*z_dst]."""

    def __init__(self, embedding_dim: int = 128, hidden_dim: int = 128,
                 dropout: float = 0.1, *, use_target_popularity: bool = False) -> None:
        super().__init__()
        if embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("embedding_dim e hidden_dim devono essere positivi")
        if not (0 <= dropout < 1):
            raise ValueError("dropout deve essere in [0,1)")
        self.use_target_popularity = bool(use_target_popularity)
        self.mlp = nn.Sequential(
            nn.Linear(4 * embedding_dim + int(self.use_target_popularity), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, embeddings: Tensor, pairs: Tensor,
                *, target_popularity: Tensor | None = None) -> Tensor:
        """Score ordered pairs; optional log1p historical target in-degree [N]."""
        if embeddings.ndim != 2:
            raise ValueError("embeddings deve avere shape [N, D]")
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
            raise ValueError("pairs deve essere un LongTensor [B, 2]")
        if pairs.device != embeddings.device:
            raise ValueError("pairs e embeddings devono essere sullo stesso device")
        if pairs.numel():
            if bool(((pairs < 0) | (pairs >= embeddings.shape[0])).any().item()):
                raise ValueError("pairs contiene indici fuori intervallo")
        src = embeddings[pairs[:, 0]]
        dst = embeddings[pairs[:, 1]]
        # Endpoint order preserves direction; the last two blocks capture
        # absolute differences and element-wise interactions.
        parts = [src, dst, (src - dst).abs(), src * dst]
        if self.use_target_popularity:
            if target_popularity is None:
                raise ValueError("Decoder con popolarita: manca il grado storico del destinatario")
            if (target_popularity.ndim != 1 or len(target_popularity) != embeddings.shape[0]
                    or target_popularity.device != embeddings.device
                    or not target_popularity.is_floating_point()):
                raise ValueError("Vettore popolarita storico non valido: atteso log1p(indegree) [N]")
            # Values are constructed by historical_target_popularity, which
            # verifies temporal eligibility. Avoid CUDA synchronization over
            # all N node degrees for every decoder minibatch.
            parts.append(target_popularity[pairs[:, 1]].unsqueeze(1))
        elif target_popularity is not None:
            raise ValueError("Il decoder standard non accetta prior di popolarita")
        vectors = torch.cat(parts, dim=-1)
        return self.mlp(vectors).squeeze(-1)

    @torch.no_grad()
    def probabilities(self, embeddings: Tensor, pairs: Tensor,
                      *, target_popularity: Tensor | None = None) -> Tensor:
        """Sigmoid of logits; scores are NOT calibrated before fitting."""
        return torch.sigmoid(self(embeddings, pairs, target_popularity=target_popularity))
