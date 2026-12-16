"""GraphSAGE mean encoder + directed MLP link predictor in PyTorch.

Two layer mean aggregation, following Hamilton, Ying & Leskovec (2017),
Inductive Representation Learning on Large Graphs, Algorithm 1.

This is a documented PyTorch ADAPTATION, not the legacy TF1 implementation:
* direction='inout' separately aggregates incoming and outgoing neighbors;
* 'undirected' uses the unique union of neighbors, closer to original GraphSAGE;
* full-neighbor sparse aggregation for now (no stochastic sampler yet);
* ordered-pair MLP decoder for directed link prediction;
* no node-ID embeddings: inductive behavior comes from text and neighbors.

Self test (NO new test script, NO training):
    python -m graphsage.models --self-test

Real converted data check (random weights, NO training):
    python -m graphsage.models --device cuda
    python -m graphsage.models --device cpu --snapshot 2016-2021
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .aggregators import Direction, MeanAggregator, build_mean_neighborhoods, MeanNeighborhoods
from .prediction import DirectedMLPDecoder

# project_root/graphsage/models.py: project_root is parents[1].
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class GraphSAGEMeanEncoder(nn.Module):
    """Two GraphSAGE mean layers, using exactly the observed graph."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        output_dim: int = 128,
        *,
        direction: Direction = "inout",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.direction = direction
        self.output_dim = output_dim
        self.layer1 = MeanAggregator(
            input_dim, hidden_dim, direction=direction, dropout=dropout
        )
        self.layer2 = MeanAggregator(
            hidden_dim, output_dim, direction=direction, dropout=dropout
        )

    def forward(self, x: Tensor, neighborhoods: MeanNeighborhoods) -> Tensor:
        """Apply both message-passing layers to the same observed neighborhoods."""
        h1 = self.layer1(x, neighborhoods)
        return self.layer2(h1, neighborhoods)


class DirectedGraphSAGELinkPredictor(nn.Module):
    """Encoder + decoder, trained by graphsage.supervised_train."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        decoder_hidden_dim: int = 128,
        *,
        direction: Direction = "inout",
        dropout: float = 0.1,
        use_target_popularity: bool = False,
    ) -> None:
        super().__init__()
        self.uses_target_popularity = bool(use_target_popularity)
        self.encoder = GraphSAGEMeanEncoder(
            input_dim, hidden_dim, embedding_dim,
            direction=direction, dropout=dropout,
        )
        self.decoder = DirectedMLPDecoder(
            embedding_dim, decoder_hidden_dim, dropout,
            use_target_popularity=use_target_popularity,
        )

    def encode(self, x: Tensor, neighborhoods: MeanNeighborhoods) -> Tensor:
        """Compute node embeddings once for the current graph context."""
        return self.encoder(x, neighborhoods)

    def score_logits(self, z: Tensor, pairs: Tensor,
                     *, target_popularity: Tensor | None = None) -> Tensor:
        """Score directed pairs using the shared embeddings and optional historical prior."""
        return self.decoder(z, pairs, target_popularity=target_popularity)

    def forward(self, x: Tensor, neighborhoods: MeanNeighborhoods, pairs: Tensor,
                *, target_popularity: Tensor | None = None) -> Tensor:
        return self.score_logits(self.encode(x, neighborhoods), pairs,
                                 target_popularity=target_popularity)


class FeatureOnlyMLPEncoder(nn.Module):
    """Two self-feature MLP layers: DistilBERT-only ablation of GraphSAGE.

    This is NOT a GraphSAGE mean aggregator. It takes NO messages from edges,
    and preserves the 2-layer output dimensions, ReLU, dropout and L2
    normalization used by GraphSAGE. Parameter counts are *not* matched.
    """

    def __init__(self, input_dim: int = 768, hidden_dim: int = 128,
                 output_dim: int = 128, *, dropout: float = 0.1) -> None:
        super().__init__()
        if min(input_dim, hidden_dim, output_dim) < 1:
            raise ValueError("Le dimensioni devono essere positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout deve essere in [0,1)")
        self.dropout = nn.Dropout(dropout)
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        for layer in (self.layer1, self.layer2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.layer1.in_features:
            raise ValueError("Feature iniziali con dimensione inattesa")
        h1 = F.normalize(F.relu(self.layer1(self.dropout(x))), p=2, dim=-1)
        return F.normalize(F.relu(self.layer2(self.dropout(h1))), p=2, dim=-1)


class FeatureOnlyLinkPredictor(nn.Module):
    """DistilBERT user features -> 2-layer MLP -> SAME directed pair decoder.

    The second argument of `encode` is intentionally ignored so the very
    same temporal training/evaluation pipeline can be reused. It must be
    None: this is asserted to prevent accidental graph dependence.
    """

    def __init__(self, input_dim: int = 768, hidden_dim: int = 128,
                 embedding_dim: int = 128, decoder_hidden_dim: int = 128,
                 *, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = FeatureOnlyMLPEncoder(input_dim, hidden_dim,
                                              embedding_dim, dropout=dropout)
        self.decoder = DirectedMLPDecoder(embedding_dim, decoder_hidden_dim, dropout)

    def encode(self, x: Tensor, neighborhoods: None = None) -> Tensor:
        if neighborhoods is not None:
            raise ValueError("La baseline feature-only non accetta adiacenze")
        return self.encoder(x)

    def score_logits(self, z: Tensor, pairs: Tensor) -> Tensor:
        return self.decoder(z, pairs)

    def forward(self, x: Tensor, neighborhoods: None, pairs: Tensor) -> Tensor:
        return self.score_logits(self.encode(x, neighborhoods), pairs)


def historical_target_popularity(edge_index: Tensor, num_nodes: int,
                                 *, device: torch.device | str,
                                 new_node_mask: Tensor | None = None) -> Tensor:
    """log1p(in-degree) from HISTORICAL inference arcs only, never from labels.

    Called independently for every temporal transition. In an inference graph
    the newly arrived users have zero degree by construction.
    """
    if (edge_index.ndim != 2 or edge_index.shape[0] != 2
            or edge_index.dtype != torch.long or num_nodes < 1):
        raise ValueError("edge_index storico atteso [2,E] int64")
    edges = edge_index.cpu()
    if edges.numel() and bool(((edges < 0) | (edges >= num_nodes)).any().item()):
        raise ValueError("Arco storico con nodo non valido")
    if new_node_mask is not None:
        m = new_node_mask.cpu().bool()
        if m.shape != (num_nodes,):
            raise ValueError("new_node_mask incompatibile")
        if edges.numel() and bool((m[edges[0]] | m[edges[1]]).any().item()):
            raise ValueError("Leakage: arco con nuovo utente nel grafo storico")
    counts = torch.bincount(edges[1], minlength=num_nodes)
    values = counts.float().log1p().to(device)
    if new_node_mask is not None and bool((values[new_node_mask.to(device)] != 0).any().item()):
        raise AssertionError("Utente nuovo con grado storico non nullo")
    return values


@dataclass
class GraphBundle:
    """Minimal loader output for the converter's graph/inference bundles."""

    node_ids: list[str]
    id_map: dict[str, int]
    x: Tensor  # CPU float32 [N,768]
    edge_index: Tensor  # CPU int64 [2,E] where src -> dst
    new_node_mask: Tensor  # CPU bool, nodes with `test=true`
    folder: Path
    prefix: str

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]


def load_bundle(folder: str | Path, *, prefix: str = "inference") -> GraphBundle:
    """Read our already-verified GraphSAGE conversion. No data are altered.

    `graph-id_map.json` maps ORIGINAL IDs as decimal strings to tensor rows.
    Do not cast original user IDs through floating point (they may be large).
    The `class_map` is a legacy placeholder, NOT a link prediction target.
    """
    folder = Path(folder)
    if prefix not in ("graph", "inference"):
        raise ValueError("prefix deve essere 'graph' o 'inference'")
    with (folder / f"{prefix}-id_map.json").open("r", encoding="utf-8") as handle:
        id_map = json.load(handle)
    if not isinstance(id_map, dict) or not all(isinstance(k, str) and type(v) is int for k, v in id_map.items()):
        raise ValueError("id_map.json: atteso dizionario ID string -> indice int")
    n = len(id_map)
    if n < 1 or set(id_map.values()) != set(range(n)):
        raise ValueError("id_map.json: indici non consecutivi/duplicati")
    node_ids = [""] * n
    for uid, index in id_map.items():
        node_ids[index] = uid

    with (folder / f"{prefix}-G.json").open("r", encoding="utf-8") as handle:
        graph = json.load(handle)
    if graph.get("directed") is not True or graph.get("multigraph") is not False:
        raise ValueError("G.json deve rappresentare un DiGraph semplice")
    nodes = graph.get("nodes")
    links = graph.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list) or len(nodes) != n:
        raise ValueError("G.json: elenchi nodi/archi non validi")
    node_flags = {}
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("id"), str):
            raise ValueError("G.json: ID nodo non valido")
        uid = node["id"]
        if uid in node_flags:
            raise ValueError("G.json: ID nodo duplicato")
        node_flags[uid] = bool(node.get("test", False))
    if set(node_flags) != set(id_map):
        raise ValueError("G.json e id_map.json hanno nodi differenti")

    edges = []
    seen = set()
    for link in links:
        if not isinstance(link, dict):
            raise ValueError("G.json: arco malformato")
        source, target = link.get("source"), link.get("target")
        if source not in id_map or target not in id_map:
            raise ValueError("G.json: arco con estremi sconosciuti")
        edge = (id_map[source], id_map[target])
        if edge[0] == edge[1] or edge in seen:
            raise ValueError("G.json: self-loop o arco duplicato")
        seen.add(edge)
        edges.append(edge)
    del seen

    features = np.load(folder / f"{prefix}-feats.npy", allow_pickle=False)
    if features.ndim != 2 or features.shape != (n, 768) or features.dtype != np.float32:
        raise ValueError(f"feats.npy: shape/dtype inattesi: {features.shape}, {features.dtype}")
    if not np.isfinite(features).all():
        raise ValueError("feats.npy contiene NaN/Inf")
    # Copy to writable CPU memory: safe for subsequent .to('cuda').
    x = torch.from_numpy(np.array(features, copy=True))
    edge_index = (torch.tensor(edges, dtype=torch.long).t().contiguous()
                  if edges else torch.empty((2, 0), dtype=torch.long))
    new_mask = torch.tensor([node_flags[uid] for uid in node_ids], dtype=torch.bool)
    if prefix == "inference" and edges:
        # In a proper inference bundle, new users have NO observed edges yet.
        if bool((new_mask[edge_index[0]] | new_mask[edge_index[1]]).any().item()):
            raise ValueError("Leakage: arco con utente nuovo presente nel grafo di inferenza")
    return GraphBundle(node_ids, id_map, x, edge_index, new_mask, folder, prefix)


def _test_small_graph() -> None:
    """Deterministic checks: neighbors, isolates, directions, decoder gradients."""
    torch.manual_seed(19)
    x = torch.tensor([
        [2., 0., 0., 1.], [1., 1., 0., 0.], [0., 4., 0., 2.],
        [2., 2., 1., 1.], [3., 3., 3., 3.],
    ])
    # 0->1, 2->1, 1->3, 3->0; node 4 isolated.
    edge_index = torch.tensor([[0, 2, 1, 3], [1, 1, 3, 0]], dtype=torch.long)
    inout = build_mean_neighborhoods(edge_index, 5, direction="inout")
    incoming, outgoing = inout.aggregate(x)
    assert torch.allclose(incoming[1], (x[0] + x[2]) / 2)
    assert torch.allclose(outgoing[1], x[3])
    assert torch.allclose(incoming[4], torch.zeros(4))
    assert torch.allclose(outgoing[4], torch.zeros(4))
    assert torch.allclose(incoming[0], x[3])
    undirected = build_mean_neighborhoods(edge_index, 5, direction="undirected")
    (any_direction,) = undirected.aggregate(x)
    assert torch.allclose(any_direction[1], (x[0] + x[2] + x[3]) / 3)
    # Check that reciprocal arcs are not counted twice as a single neighbor.
    reciprocal = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    union = build_mean_neighborhoods(reciprocal, 3, direction="undirected")
    assert torch.allclose(union.aggregate(x[:3])[0][0], x[1])

    predictor = DirectedGraphSAGELinkPredictor(
        input_dim=4, hidden_dim=8, embedding_dim=6,
        decoder_hidden_dim=10, direction="inout", dropout=0.0,
    )
    pairs = torch.tensor([[0, 1], [1, 0], [4, 1], [3, 2]], dtype=torch.long)
    logits = predictor(x, inout, pairs)
    assert logits.shape == (4,) and bool(torch.isfinite(logits).all())
    loss = F.binary_cross_entropy_with_logits(logits, torch.tensor([1., 0., 0., 1.]))
    loss.backward()
    assert predictor.encoder.layer1.linear.weight.grad is not None
    assert predictor.encoder.layer2.linear.weight.grad is not None
    assert predictor.decoder.mlp[0].weight.grad is not None
    assert torch.isfinite(predictor.decoder.mlp[0].weight.grad).all()
    # Incoming/outgoing operators cannot be swapped unnoticed.
    inverted = build_mean_neighborhoods(edge_index.flip(0), 5, direction="inout")
    assert not torch.allclose(inout.aggregate(x)[0], inverted.aggregate(x)[0])
    # Dense reference for BOTH encoder layers; isolates have only a self path.
    with torch.no_grad():
        dense_in = inout.incoming.to_dense()
        dense_out = inout.outgoing.to_dense()
        expected = x
        for layer in (predictor.encoder.layer1, predictor.encoder.layer2):
            expected = F.normalize(F.relu(layer.linear(torch.cat(
                (expected, dense_in @ expected, dense_out @ expected), dim=-1))), p=2, dim=-1)
        torch.testing.assert_close(predictor.encode(x, inout), expected)
        # A relabeling of tensor rows must only relabel embeddings, not scores.
        permutation = torch.tensor([4, 2, 0, 3, 1])
        inverse = torch.argsort(permutation)
        permuted_graph = build_mean_neighborhoods(inverse[edge_index], 5)
        permuted_z = predictor.encode(x[permutation], permuted_graph)
        torch.testing.assert_close(permuted_z, expected[permutation])
        torch.testing.assert_close(predictor.score_logits(permuted_z, inverse[pairs]), logits)
    baseline = FeatureOnlyLinkPredictor(
        input_dim=4, hidden_dim=8, embedding_dim=6,
        decoder_hidden_dim=10, dropout=0.0,
    ).eval()
    b_logits = baseline(x, None, pairs)
    assert b_logits.shape == (4,) and bool(torch.isfinite(b_logits).all())
    # The feature-only encoder cannot access neighborhoods; reversal changes nothing.
    assert torch.allclose(baseline.encode(x, None), baseline.encoder(x))
    try:
        baseline.encode(x, inout)
    except ValueError:
        pass
    else:
        raise AssertionError("La baseline non deve accettare un grafo")
    F.binary_cross_entropy_with_logits(
        b_logits, torch.tensor([1., 0., 0., 1.])
    ).backward()
    assert baseline.encoder.layer1.weight.grad is not None
    assert baseline.encoder.layer2.weight.grad is not None
    assert baseline.decoder.mlp[0].weight.grad is not None
    print("[OK] Self-test: GraphSAGE + baseline feature-only, direzione, isolati, decoder, gradienti")


def _check_future_separation(bundle: GraphBundle) -> tuple[Tensor, int]:
    """Check every positive held out from inference graph, choose up to 8 test pairs."""
    expected = bundle.folder / "positive_edges.edg"
    if not expected.is_file():
        raise FileNotFoundError(f"Manca la ground truth separata: {expected}")
    existing = set(zip(bundle.edge_index[0].tolist(), bundle.edge_index[1].tolist()))
    selected = []
    count = 0
    with expected.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            cols = line.split()
            if len(cols) != 2:
                raise ValueError(f"positive_edges.edg: riga {number} malformata")
            u, v = cols
            if u not in bundle.id_map or v not in bundle.id_map:
                raise ValueError(f"positive_edges.edg: riga {number}, ID sconosciuto")
            pair = (bundle.id_map[u], bundle.id_map[v])
            if pair[0] == pair[1] or pair in existing:
                raise ValueError(f"Leakage: positivo futuro gia' presente nel grafo (riga {number})")
            count += 1
            if len(selected) < 8:
                selected.append(pair)
    if count == 0:
        raise ValueError("Ground truth vuota: impossibile testare il decoder")
    return torch.tensor(selected, dtype=torch.long), count


def _test_real_bundle(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA richiesta, ma torch.cuda.is_available() e' False")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    root = args.data_root
    if args.snapshot:
        folder = root / "snapshots" / args.snapshot
        prefix = "graph"
    else:
        folder = root / "transitions" / args.transition
        prefix = "inference"
    print(f"[INFO] Lettura bundle: {folder}")
    bundle = load_bundle(folder, prefix=prefix)
    print(f"[OK] Grafo: {bundle.num_nodes:,} utenti; {bundle.num_edges:,} archi; "
          f"features={tuple(bundle.x.shape)}; utenti nuovi={int(bundle.new_node_mask.sum()):,}")
    if prefix == "inference":
        test_pairs, n_held_out = _check_future_separation(bundle)
        print(f"[OK] Ground truth separata: {n_held_out:,} archi futuri, zero leakage strutturale")
    else:
        test_pairs = bundle.edge_index[:, :8].t().contiguous()
        if test_pairs.numel() == 0:
            raise ValueError("Grafo vuoto: impossibile testare il decoder")
    neighborhoods = build_mean_neighborhoods(
        bundle.edge_index, bundle.num_nodes, direction=args.direction, device=device,
    )
    model = DirectedGraphSAGELinkPredictor(
        input_dim=bundle.x.shape[1], hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        decoder_hidden_dim=args.hidden_dim,
        direction=args.direction, dropout=0.1,
    ).to(device).eval()
    with torch.inference_mode():
        z = model.encode(bundle.x.to(device), neighborhoods)
        logits = model.score_logits(z, test_pairs.to(device))
        probabilities = torch.sigmoid(logits)
    if z.shape != (bundle.num_nodes, args.embedding_dim) or not bool(torch.isfinite(z).all().item()):
        raise ValueError("Output GraphSAGE con shape inattesa o valori non finiti")
    if (not bool(torch.isfinite(probabilities).all().item())
            or not bool(((probabilities >= 0) & (probabilities <= 1)).all().item())):
        raise ValueError("Decoder produce probabilita' non valide")
    print(f"[OK] Forward {device}: embedding={tuple(z.shape)}; "
          f"logits={tuple(logits.shape)}; sigmoid in [0,1]")
    print("[NOTA] Pesi casuali, NON sono predizioni addestrate.")
    print("[COMPLETATO] Test GraphSAGE/MLP terminato. Nessun file generato, nessun training.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Test matematici senza dati reali")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--direction", choices=("inout", "undirected"), default="inout")
    parser.add_argument("--data-root", type=Path,
                        default=PROJECT_ROOT / "processed" / "graphsage_temporal")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--transition", default="2016-2021__to__2022")
    choice.add_argument("--snapshot", default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=128)
    args = parser.parse_args()
    _test_small_graph()
    if not args.self_test:
        _test_real_bundle(args)
    else:
        print("[COMPLETATO] Self-test interni superati: nessun dato reale letto")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError, KeyError) as exc:
        raise SystemExit(f"[ERRORE GraphSAGE] {exc}") from exc
