"""Training TEMPORALE e INDUTTIVO di GraphSAGE mean + MLP (PyTorch).

Adattamento (non compatibile con TF1) di supervised_train.py della repo GraphSAGE.
L'obiettivo NON e' la node classification originale, ma la link prediction
orientata con nuovi utenti e feature DistilBERT.

Cronologia fissata PRIMA del training:
  TRAIN: 2016-2021 -> 2022; 2022 -> 2023; 2023 -> 2024
  VALID: 2024 -> Jan-Jul 25
  TEST:  Jan-Jul 25 -> Jul 25, valutato UNA SOLA VOLTA dopo model selection.

Per ogni transizione, l'encoder vede SOLTANTO il grafo storico (snapshot t),
con i nuovi nodi isolati e le loro feature testuali dello snapshot t+1.
I positivi di t+1 sono usati solo come label, non come archi di aggregazione.
Il negative sampling esclude tutte le label positive dello stesso snapshot.

NON conoscere i timestamp reali degli archi: 'nuovo' = osservato per la prima
volta nello snapshot, non necessariamente creato in quel periodo.

Per esperimenti esplorativi usare --validation-only: la cartella di test NON viene letta.

Metriche su negativi campionati = valutazione artificiale bilanciata.
MAP candidate-complete, curve PR su popolazione e metriche topologiche saranno
implementate in una fase successiva; non interpretarli come risultati finali.

Ablazione GraphSAGE + prior: --model-type graphsage_popularity --rolling-stage 3.
Il prior e' log1p(in-degree storico del target) calcolato separatamente
per ogni transizione. Le label di arrivo non vengono usate per calcolarlo.

Esempi:
  python -m graphsage.supervised_train --self-test
  python -m graphsage.supervised_train --dry-run
  python -m graphsage.supervised_train --smoke-test --device cuda
  python -m graphsage.supervised_train --validation-only --device cuda --epochs 5 --train-max-positives 15000 --validation-max-positives 10000
  python -m graphsage.supervised_train --device cuda --epochs 20 --patience 5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .aggregators import MeanNeighborhoods, build_mean_neighborhoods
from .metrics import best_f1_threshold, binary_evaluation
from .minibatch import SampledPairs, TransitionPairs, load_transition, sample_directed_negatives
from .models import (DirectedGraphSAGELinkPredictor, FeatureOnlyLinkPredictor,
                     historical_target_popularity, PROJECT_ROOT)

TRAIN_TRANSITIONS = (
    "2016-2021__to__2022",
    "2022__to__2023",
    "2023__to__2024",
)
VALIDATION_TRANSITION = "2024__to__Jan-Jul_25"
TEST_TRANSITION = "Jan-Jul_25__to__Jul_25"
ALL_TRANSITIONS = (*TRAIN_TRANSITIONS, VALIDATION_TRANSITION, TEST_TRANSITION)
EXPECTED_PERIODS = {
    "2016-2021__to__2022": ("2016-2021", "2022"),
    "2022__to__2023": ("2022", "2023"),
    "2023__to__2024": ("2023", "2024"),
    "2024__to__Jan-Jul_25": ("2024", "Jan-Jul 25"),
    "Jan-Jul_25__to__Jul_25": ("Jan-Jul 25", "Jul 25"),
}


@dataclass(frozen=True)
class FeatureScaler:
    mean: Tensor  # CPU float32 [D], fitted on training snapshots ONLY
    std: Tensor  # CPU float32 [D]
    examples: int

    @classmethod
    def fit(cls, train_contexts: list[TransitionPairs]) -> "FeatureScaler":
        """Pooled per-feature z-score; never fit on validation or test."""
        n = 0
        total = None
        squares = None
        for context in train_contexts:
            x = context.bundle.x.to(dtype=torch.float64)
            n += x.shape[0]
            if total is None:
                total = torch.zeros(x.shape[1], dtype=torch.float64)
                squares = torch.zeros(x.shape[1], dtype=torch.float64)
            total += x.sum(dim=0)
            squares += x.square().sum(dim=0)
        if n < 2 or total is None or squares is None:
            raise ValueError("Numero insufficiente di feature di training")
        mu = total / n
        variance = (squares / n - mu.square()).clamp_min(0.0)
        std = variance.sqrt().clamp_min(1e-4)
        return cls(mu.float(), std.float(), n)

    def transform(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != len(self.mean):
            raise ValueError("Dimensione delle feature incompatibile con lo scaler")
        return (features - self.mean) / self.std


@dataclass
class RuntimeContext:
    data: TransitionPairs
    features: Tensor  # normalized, on device
    neighborhoods: MeanNeighborhoods | None
    target_popularity: Tensor | None = None  # log1p historical in-degree, per transition


def fix_seeds(seed: int) -> None:
    if seed < 0:
        raise ValueError("Il seed deve essere >= 0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in {"cuda", "cpu"}:
        raise ValueError("--device deve essere cpu, cuda oppure auto")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile in questa installazione PyTorch")
    return torch.device(name)


def prepare_context(data: TransitionPairs, scaler: FeatureScaler,
                    device: torch.device, direction: str,
                    *, model_type: str = "graphsage") -> RuntimeContext:
    features = scaler.transform(data.bundle.x).to(device=device)
    # Important for the ablation: do NOT construct or use any adjacency at all.
    if model_type == "features_only":
        neighborhoods = None
    elif model_type in ("graphsage", "graphsage_popularity"):
        neighborhoods = build_mean_neighborhoods(
            data.bundle.edge_index, data.bundle.num_nodes, direction=direction, device=device
        )
    else:
        raise ValueError(f"Tipo di modello sconosciuto: {model_type}")
    target_popularity = (historical_target_popularity(
        data.bundle.edge_index, data.bundle.num_nodes, device=device,
        new_node_mask=data.bundle.new_node_mask,
    ) if model_type == "graphsage_popularity" else None)
    return RuntimeContext(data, features, neighborhoods, target_popularity)


def _score_context(model: nn.Module, embeddings: Tensor, pairs: Tensor,
                   context: RuntimeContext) -> Tensor:
    if getattr(model, "uses_target_popularity", False):
        if context.target_popularity is None:
            raise ValueError("Contesto senza prior di popolarita storica")
        return model.score_logits(embeddings, pairs,
                                  target_popularity=context.target_popularity)
    if context.target_popularity is not None:
        raise ValueError("Contesto di popolarita incompatibile con modello standard")
    return model.score_logits(embeddings, pairs)


def train_one_context(model: nn.Module,
                      optimizer: torch.optim.Optimizer,
                      context: RuntimeContext, examples: SampledPairs,
                      *, batch_size: int, seed: int, clip_grad: float) -> float:
    """One update per temporal context; GraphSAGE encoding shared across batches.

    Optimization: decode from a detached leaf embedding and accumulate gradients
    for that leaf across chunks; then backpropagate the accumulated leaf gradient
    through the encoder ONCE. This avoids traversing the entire graph hundreds of
    times and does not require retain_graph=True for decoder chunks.
    No future edges are ever added to adjacency.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    z = model.encode(context.features, context.neighborhoods)
    z_for_decoder = z.detach().requires_grad_(True)
    n = len(examples.labels)
    if not n:
        raise ValueError("Batch di training vuoto")
    if batch_size < 1:
        raise ValueError("batch_size deve essere >= 1")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    running = 0.0
    for start in range(0, n, batch_size):
        positions = torch.from_numpy(permutation[start:start+batch_size].copy())
        pairs = examples.pairs[positions].to(z.device)
        labels = examples.labels[positions].to(z.device)
        logits = _score_context(model, z_for_decoder, pairs, context)
        summed_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
        if not bool(torch.isfinite(summed_loss).item()):
            raise FloatingPointError("Loss non finita")
        (summed_loss / n).backward()
        running += float(summed_loss.detach().item())
    if z_for_decoder.grad is None:
        raise RuntimeError("Gradiente encoder non disponibile")
    z.backward(z_for_decoder.grad)
    if clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad, error_if_nonfinite=True)
    optimizer.step()
    return running / n


@torch.inference_mode()
def predict_probabilities(model: nn.Module,
                          context: RuntimeContext, examples: SampledPairs,
                          *, batch_size: int) -> np.ndarray:
    model.eval()
    z = model.encode(context.features, context.neighborhoods)
    n = len(examples.labels)
    scores = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        pairs = examples.pairs[start:end].to(z.device)
        logits = _score_context(model, z, pairs, context)
        scores[start:end] = logits.sigmoid().cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Score della validazione/test non finiti")
    return scores


def _sample(data: TransitionPairs, *, k: int, seed: int,
            max_positives: int | None = None) -> SampledPairs:
    return sample_directed_negatives(data, negatives_per_positive=k,
                                     seed=seed, max_positives=max_positives)


def _check_temporal_metadata(name: str, meta: dict) -> None:
    expected_source, expected_target = EXPECTED_PERIODS[name]
    if meta.get("training_snapshot") != expected_source or meta.get("test_snapshot") != expected_target:
        raise ValueError(f"Periodo errato nella transizione {name}: {meta.get('training_snapshot')} -> {meta.get('test_snapshot')}")
    if meta.get("strict_no_future_edge_in_inference_graph") is not True:
        raise ValueError(f"{name}: metadata senza conferma della separazione degli archi futuri")
    if meta.get("new_edges_old_to_old") != 0:
        raise ValueError(f"{name}: archi old->old inattesi, protocollo cold-start non applicabile")
    if meta.get("train_edges_known") != meta.get("inference_graph_edges"):
        raise ValueError(f"{name}: grafo storico diverso dagli archi noti")


def _read(name: str, root: Path) -> TransitionPairs:
    path = root / "transitions" / name
    if not path.is_dir():
        raise FileNotFoundError(f"Transizione assente: {path}")
    result = load_transition(path)
    _check_temporal_metadata(name, result.metadata)
    print(f"[OK] {name}: {result.bundle.num_nodes:,} utenti, "
          f"{result.bundle.num_edges:,} archi storici, "
          f"{len(result.positive_pairs):,} label positive")
    return result


def _summary_metadata(data_root: Path) -> None:
    for name in ALL_TRANSITIONS:
        meta_path = data_root / "transitions" / name / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Manca {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _check_temporal_metadata(name, meta)
        print(f"[OK] {name}: "
              f"{meta['inference_graph_nodes']:,} utenti, "
              f"{meta['inference_graph_edges']:,} archi storici, "
              f"{meta['future_positive_edges_separate']:,} positivi")
    print("[COMPLETATO] Dry run: split temporale presente; nessun modello addestrato o file generato")


def _atomic_save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tmp_", suffix=path.suffix, dir=path.parent)
    try:
        os.close(fd)
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Atomic report export, no dependency on Pandas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _provenance(args: argparse.Namespace, *, model_type: str,
                reference_report: Path | None = None) -> dict:
    code_names = ("aggregators.py", "models.py", "prediction.py",
                  "minibatch.py", "metrics.py", "supervised_train.py")
    code_root = Path(__file__).resolve().parent
    data_manifest = args.data_root / "conversion_manifest.json"
    # Hash only TRAIN+VALIDATION inputs, NEVER the held-out test files.
    source_names = ("inference-G.json", "inference-id_map.json",
                    "inference-feats.npy", "positive_edges.edg", "metadata.json")
    data_sha256 = {
        period: {
            name: _sha256(args.data_root / "transitions" / period / name)
            for name in source_names
        }
        for period in (*TRAIN_TRANSITIONS, VALIDATION_TRANSITION)
    }
    return {
        "schema_version": 1,
        "model_type": model_type,
        "command": "python -m graphsage.supervised_train",
        "cli_arguments": {k: str(v) if isinstance(v, Path) else v
                          for k, v in vars(args).items()},
        "environment": {
            "python": sys.version.split()[0],
            "os": platform.platform(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if str(args.device) == "cuda" and torch.cuda.is_available() else str(args.device),
            "determinism_note": "Seed fissato; calcolo CUDA non garantito bitwise-deterministico",
        },
        "code_sha256": {name: _sha256(code_root / name) for name in code_names},
        "training_and_validation_data_sha256": data_sha256,
        "conversion_manifest_sha256": _sha256(data_manifest) if data_manifest.is_file() else None,
        "comparison_reference_report_sha256": (
            _sha256(reference_report) if reference_report is not None else None
        ),
        "no_test_labels_read": bool(args.validation_only),
    }


def _validate_reference_report(path: Path, args: argparse.Namespace) -> dict:
    """Require matching sampled validation protocol before making comparison."""
    if args.model_type != "features_only" or not args.validation_only:
        raise ValueError("--compare-report richiede --model-type features_only --validation-only")
    ref = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ref, dict) or ref.get("test") is not None:
        raise ValueError("Il report di riferimento non deve contenere risultati test")
    protocol = ref.get("protocol", {})
    if protocol.get("validation") != VALIDATION_TRANSITION or protocol.get("training") != list(TRAIN_TRANSITIONS):
        raise ValueError("Il report non ha gli stessi split temporali")
    if protocol.get("test_usage") != "never evaluated (validation-only)":
        raise ValueError("Il report di riferimento non e' validation-only")
    params = ref.get("hyperparameters", {})
    expected = {
        "seed": args.seed,
        "negatives_per_positive": args.negatives_per_positive,
        "train_max_positives": args.train_max_positives,
        "validation_max_positives": args.validation_max_positives,
        "hidden_dim": args.hidden_dim,
        "embedding_dim": args.embedding_dim,
        "decoder_hidden_dim": args.decoder_hidden_dim,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "clip_grad": args.clip_grad,
    }
    # epochs_max and patience are TRAINING BUDGET, not validation protocol.
    # Each architecture can need a different time to converge; requiring
    # identical values would reject legitimate comparisons. Both are still
    # recorded below in the comparison report for full transparency.
    differences = {name: (params.get(name), value) for name, value in expected.items()
                   if params.get(name) != value}
    if differences:
        raise ValueError(f"Esperimenti non confrontabili: parametri discordanti: {differences}")
    if not isinstance(ref.get("validation_best"), dict):
        raise ValueError("Il report di riferimento manca di validation_best")
    return ref


def _comparison(ref: dict, baseline: dict) -> tuple[dict, list[str], list[dict]]:
    """Report validation-only; negative deltas mean GraphSAGE performed better."""
    fields = (
        "roc_auc_sampled", "average_precision_sampled", "f1_sampled",
        "precision_sampled", "recall_sampled", "sampled_map_mixed_sources",
    )
    rows = []
    for key in fields:
        graph = ref["validation_best"].get(key)
        feat = baseline.get(key)
        rows.append({
            "metric": key,
            "graphsage": graph,
            "features_only": feat,
            "delta_baseline_minus_graphsage": (
                float(feat) - float(graph) if graph is not None and feat is not None else None
            ),
        })
    return {
        "scope": "validation sampled 1:k only; not candidate-complete ranking",
        "selection": "each model at its own best validation epoch",
        "interpretation": "negative delta = GraphSAGE higher metric",
        "param_count_warning": "encoders differ in number of trainable parameters; same node feature source and directed decoder",
        "models": {
            "graphsage": {"best_epoch": ref["best_epoch"]},
            "features_only": {"best_epoch": None},
        },
        "metrics": rows,
    }, list(rows[0]), rows


def _self_test() -> None:
    from .models import GraphBundle
    from .minibatch import TransitionPairs
    # Fully artificial tiny graph: numerical/gradient check, no user data.
    ids = [str(x) for x in range(6)]
    feats = torch.tensor([[.1,.2], [.2,.4], [.4,.8], [1.,0.], [0.,1.], [1.,1.]])
    bundle = GraphBundle(ids, {s:i for i,s in enumerate(ids)}, feats,
                         torch.tensor([[0,1],[1,2]], dtype=torch.long),
                         torch.tensor([0,0,0,1,1,1], dtype=torch.bool),
                         Path("unused"), "inference")
    positives = {(0,3), (3,1), (3,4), (5,2)}
    data = TransitionPairs(bundle, torch.tensor(sorted(positives), dtype=torch.long),
                           {(0,1),(1,2)}, positives, {})
    scaler = FeatureScaler.fit([data]); assert scaler.examples == 6
    device = torch.device("cpu")
    context = prepare_context(data, scaler, device, "inout")
    samples = _sample(data, k=1, seed=7)
    net = DirectedGraphSAGELinkPredictor(input_dim=2, hidden_dim=8,
                                         embedding_dim=6, decoder_hidden_dim=9,
                                         dropout=0.0)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    before = net.encoder.layer1.linear.weight.detach().clone()
    loss = train_one_context(net, optimizer, context, samples,
                             batch_size=3, seed=1, clip_grad=1.0)
    assert np.isfinite(loss) and not torch.equal(before, net.encoder.layer1.linear.weight)
    scores = predict_probabilities(net, context, samples, batch_size=4)
    assert scores.shape == (8,)
    ev = binary_evaluation(samples.labels.numpy(), scores,
                           threshold=best_f1_threshold(samples.labels.numpy(), scores),
                           source_indices=samples.pairs[:,0].numpy())
    assert 0 <= ev.roc_auc <= 1 and 0 <= ev.f1 <= 1
    # A popularity prior must be entirely determined by the historical edge_index.
    popularity_ctx = prepare_context(data, scaler, device, "inout",
                                     model_type="graphsage_popularity")
    assert torch.allclose(popularity_ctx.target_popularity,
                          torch.tensor([0.0, float(np.log(2)), float(np.log(2)), 0, 0, 0]))
    altered_labels = TransitionPairs(bundle,
        torch.tensor([[0, 5], [3, 0]], dtype=torch.long), data.historical_edges,
        {(0, 5), (3, 0)}, {})
    altered_ctx = prepare_context(altered_labels, scaler, device, "inout",
                                  model_type="graphsage_popularity")
    assert torch.equal(popularity_ctx.target_popularity, altered_ctx.target_popularity)
    # A future edge accidentally injected into the inference graph is rejected.
    try:
        historical_target_popularity(
            torch.tensor([[0, 3], [3, 1]], dtype=torch.long), 6,
            device=device, new_node_mask=bundle.new_node_mask)
        raise AssertionError("Arco futuro nel grafo storico non rilevato")
    except ValueError:
        pass
    popularity_net = DirectedGraphSAGELinkPredictor(
        input_dim=2, hidden_dim=8, embedding_dim=6, decoder_hidden_dim=9,
        dropout=0.0, use_target_popularity=True)
    popularity_opt = torch.optim.AdamW(popularity_net.parameters(), lr=1e-3)
    prior_loss = train_one_context(popularity_net, popularity_opt, popularity_ctx,
                                   samples, batch_size=3, seed=1, clip_grad=1.0)
    assert np.isfinite(prior_loss)
    prior_scores = predict_probabilities(popularity_net, popularity_ctx, samples, batch_size=4)
    assert prior_scores.shape == scores.shape and np.isfinite(prior_scores).all()
    try:
        popularity_net.score_logits(torch.rand(6, 6), torch.tensor([[0, 1]]))
        raise AssertionError("Prior mancante non rilevato")
    except ValueError:
        pass
    # Decoder standard state dict remains exactly compatible with old checkpoints.
    assert "decoder.mlp.0.weight" in net.state_dict()
    assert net.decoder.mlp[0].in_features == 4 * 6
    assert popularity_net.decoder.mlp[0].in_features == 4 * 6 + 1
    baseline_ctx = prepare_context(data, scaler, device, "inout", model_type="features_only")
    assert baseline_ctx.neighborhoods is None
    baseline = FeatureOnlyLinkPredictor(input_dim=2, hidden_dim=8,
                                        embedding_dim=6, decoder_hidden_dim=9,
                                        dropout=0.0)
    baseline_opt = torch.optim.AdamW(baseline.parameters(), lr=1e-3)
    old = baseline.encoder.layer1.weight.detach().clone()
    baseline_loss = train_one_context(baseline, baseline_opt, baseline_ctx, samples,
                                       batch_size=3, seed=1, clip_grad=1.0)
    assert np.isfinite(baseline_loss) and not torch.equal(old, baseline.encoder.layer1.weight)
    baseline_scores = predict_probabilities(baseline, baseline_ctx, samples, batch_size=4)
    assert baseline_scores.shape == scores.shape and np.isfinite(baseline_scores).all()
    # Identical negative-sampling seed means identical positives/negatives.
    again = _sample(data, k=1, seed=7)
    assert torch.equal(again.pairs, samples.pairs) and torch.equal(again.labels, samples.labels)
    print("[OK] Self-test training: GraphSAGE + baseline senza adiacenze, gradienti e campioni riproducibili")


def run(args: argparse.Namespace) -> None:
    if args.self_test:
        _self_test()
        print("[COMPLETATO] Self-test senza dataset e senza scrittura di file")
        return
    if args.model_type == "graphsage_popularity":
        raise ValueError("graphsage_popularity richiede --rolling-stage (stage 3 per l'ablazione)")
    if args.dry_run:
        _summary_metadata(args.data_root)
        return
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        raise ValueError("batch_size, epochs e patience devono essere >= 1")
    if args.lr <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        raise ValueError("Iperparametri di ottimizzazione non validi")
    if args.negatives_per_positive < 1:
        raise ValueError("Numero di negativi per positivo non valido")
    if args.train_max_positives is not None and args.train_max_positives < 1:
        raise ValueError("train-max-positives deve essere positivo")
    if args.validation_max_positives is not None and args.validation_max_positives < 1:
        raise ValueError("validation-max-positives deve essere positivo")
    if args.validation_max_positives is not None and not args.validation_only:
        raise ValueError("--validation-max-positives richiede --validation-only: il test finale non va usato in prove esplorative")
    if args.validation_only and args.smoke_test:
        raise ValueError("--validation-only e --smoke-test sono alternativi")
    if args.smoke_test:
        if args.train_max_positives is not None:
            raise ValueError("--smoke-test imposta autonomamente i limiti di campionamento")
        print("[SMOKE TEST] 1 epoca, fino a 64 positivi di training + 64 validation, "
              "nessun test finale, nessun checkpoint salvato")

    if args.compare_report is not None and (args.smoke_test or args.self_test or args.dry_run):
        raise ValueError("--compare-report utilizzabile solo nel training validation-only")
    comparison_ref = (_validate_reference_report(args.compare_report, args)
                      if args.compare_report is not None else None)
    checkpoint_name = ("graphsage_mean_temporal.pt" if args.model_type == "graphsage"
                       else "features_only_temporal.pt")
    if any(dim < 1 for dim in (args.hidden_dim, args.embedding_dim, args.decoder_hidden_dim)):
        raise ValueError("Le dimensioni del modello devono essere >= 1")
    if not args.smoke_test and not args.overwrite:
        for path in (args.output_dir / checkpoint_name, args.output_dir / "metrics.json",
                     args.output_dir / "history.csv", args.output_dir / "run_manifest.json",
                     args.output_dir / "comparison_validation.json",
                     args.output_dir / "comparison_validation.csv"):
            if path.exists():
                raise FileExistsError(f"Output gia' presente: {path}. Usare --output-dir diverso oppure --overwrite")
    fix_seeds(args.seed)
    device = resolve_device(args.device)
    print(f"[INFO] Device: {device}; seed={args.seed}; modello={args.model_type}; "
          f"direzione={args.direction if args.model_type == 'graphsage' else 'N/A (nessuna adiacenza)'}")
    training_names = TRAIN_TRANSITIONS[:1] if args.smoke_test else TRAIN_TRANSITIONS
    training_data = [_read(name, args.data_root) for name in training_names]
    validation_data = _read(VALIDATION_TRANSITION, args.data_root)
    # The TEST transition is intentionally NOT loaded before model selection.
    scaler = FeatureScaler.fit(training_data)
    print(f"[OK] Standardizzazione: {scaler.examples:,} righe di feature SOLO training")
    train_contexts = [prepare_context(data, scaler, device, args.direction, model_type=args.model_type)
                      for data in training_data]
    validation_context = prepare_context(validation_data, scaler, device, args.direction,
                                         model_type=args.model_type)
    validation_samples = _sample(
        validation_data, k=args.negatives_per_positive,
        seed=args.seed + 222222,
        max_positives=64 if args.smoke_test else args.validation_max_positives,
    )
    if args.model_type == "graphsage":
        model = DirectedGraphSAGELinkPredictor(
            input_dim=768, hidden_dim=args.hidden_dim, embedding_dim=args.embedding_dim,
            decoder_hidden_dim=args.decoder_hidden_dim, direction=args.direction,
            dropout=args.dropout,
        ).to(device)
    else:
        model = FeatureOnlyLinkPredictor(
            input_dim=768, hidden_dim=args.hidden_dim, embedding_dim=args.embedding_dim,
            decoder_hidden_dim=args.decoder_hidden_dim, dropout=args.dropout,
        ).to(device)
    encoder_parameters = sum(p.numel() for p in model.encoder.parameters())
    decoder_parameters = sum(p.numel() for p in model.decoder.parameters())
    print(f"[INFO] Parametri addestrabili: encoder={encoder_parameters:,}, "
          f"decoder={decoder_parameters:,}, totale={encoder_parameters + decoder_parameters:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    best_auc = -1.0
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    best_threshold = .5
    best_val_report = None
    history: list[dict] = []
    epochs = 1 if args.smoke_test else args.epochs
    limit = 64 if args.smoke_test else args.train_max_positives
    for epoch in range(1, epochs + 1):
        losses = []
        for i, context in enumerate(train_contexts):
            sampled = _sample(context.data, k=args.negatives_per_positive,
                              seed=args.seed + epoch * 1009 + i * 17,
                              max_positives=limit)
            loss = train_one_context(
                model, optimizer, context, sampled,
                batch_size=args.batch_size,
                seed=args.seed + epoch * 997 + i,
                clip_grad=args.clip_grad,
            )
            losses.append(loss)
        val_scores = predict_probabilities(model, validation_context, validation_samples,
                                           batch_size=args.batch_size)
        val_y = validation_samples.labels.numpy()
        threshold = best_f1_threshold(val_y, val_scores)
        val_report = binary_evaluation(val_y, val_scores, threshold=threshold,
                                       source_indices=validation_samples.pairs[:, 0].numpy())
        loss_avg = float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss_mean_over_transitions": loss_avg,
                        "val": val_report.as_dict()})
        print(f"[EPOCA {epoch:02d}/{epochs:02d}] loss={loss_avg:.5f}; "
              f"val AUC={val_report.roc_auc:.4f}, "
              f"AP={val_report.average_precision_sampled:.4f}, "
              f"F1={val_report.f1:.4f} (threshold={threshold:.4f})")
        if val_report.roc_auc > best_auc + 1e-7:
            best_auc = val_report.roc_auc
            best_epoch = epoch
            best_threshold = threshold
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            best_val_report = val_report
        elif epoch - best_epoch >= args.patience:
            print(f"[EARLY STOPPING] Nessun miglioramento validation AUC da {args.patience} epoche")
            break

    if args.smoke_test:
        print("[COMPLETATO] Smoke test riuscito. Nessuna valutazione test, nessun file creato")
        return

    if best_state is None or best_val_report is None:
        raise RuntimeError("Training terminato senza modello selezionabile")
    model.load_state_dict(best_state)
    print(f"[BEST] Epoca {best_epoch}, validation AUC campionata={best_auc:.4f}")
    test_report = None
    if args.validation_only:
        print("[VALIDATION ONLY] Nessuna etichetta del test finale letta; checkpoint selezionato sulla validation")
    else:
        # Only now open test data and labels, after best epoch/threshold were fixed.
        test_data = _read(TEST_TRANSITION, args.data_root)
        test_context = prepare_context(test_data, scaler, device, args.direction,
                                       model_type=args.model_type)
        test_samples = _sample(test_data, k=args.negatives_per_positive,
                               seed=args.seed + 333333)
        test_scores = predict_probabilities(model, test_context, test_samples,
                                            batch_size=args.batch_size)
        test_report = binary_evaluation(test_samples.labels.numpy(), test_scores,
                                        threshold=best_threshold,
                                        source_indices=test_samples.pairs[:, 0].numpy())
        print(f"[TEST FINALE] AUC campionata={test_report.roc_auc:.4f}, "
              f"AP campionata={test_report.average_precision_sampled:.4f}, "
              f"P={test_report.precision:.4f}, R={test_report.recall:.4f}, "
              f"F1={test_report.f1:.4f}")
        print("[ATTENZIONE] Campioni 1:k: AP, F1, precision e sampled MAP non "
              "rappresentano il ranking sull'intero spazio candidato")

    checkpoint = {
        "model_type": args.model_type,
        "model_state_dict": best_state,
        "normalizer_mean": scaler.mean,
        "normalizer_std": scaler.std,
        "normalizer_train_rows": scaler.examples,
        "model_config": {
            "input_dim": 768, "hidden_dim": args.hidden_dim,
            "embedding_dim": args.embedding_dim,
            "decoder_hidden_dim": args.decoder_hidden_dim,
            "direction": args.direction if args.model_type == "graphsage" else None,
            "dropout": args.dropout,
            "model_type": args.model_type,
        },
        "training_transitions": list(TRAIN_TRANSITIONS),
        "validation_transition": VALIDATION_TRANSITION,
        "test_transition": TEST_TRANSITION,
        "best_epoch": best_epoch,
        "threshold_from_validation": best_threshold,
        "seed": args.seed,
    }
    report = {
        "schema_version": 2,
        "model_type": args.model_type,
        "parameter_counts": {
            "encoder": encoder_parameters,
            "decoder": decoder_parameters,
            "total": encoder_parameters + decoder_parameters,
        },
        "protocol": {
            "training": list(TRAIN_TRANSITIONS),
            "validation": VALIDATION_TRANSITION,
            "test": TEST_TRANSITION,
            "negative_sampling": "directed, 3 categories stratified, class-balanced, exclude all target positives",
            "feature_scaler_fit": "training transitions only",
            "model_selection": "max validation ROC-AUC sampled; best F1 threshold from validation",
            "test_usage": "never evaluated (validation-only)" if args.validation_only else "single evaluation after model selection",
            "timestamp_warning": "archi osservati in snapshot, non timestamp reali di creazione",
            "no_future_edges_in_aggregation": True,
            "uses_graph_edges_for_encoding": args.model_type == "graphsage",
            "feature_source": "DistilBERT post mean -> user mean, 768 dimensions",
            "feature_access": "arrival snapshot user posts; graph context from previous snapshot only",
            "baseline_caveat": "same decoder, dimensions and sampling but fewer encoder parameters" if args.model_type == "features_only" else None,
            "metrics_scope": "sampled candidates only, NOT candidate-complete MAP",
        },
        "hyperparameters": {
            "epochs_max": args.epochs, "patience": args.patience,
            "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "clip_grad": args.clip_grad,
            "negatives_per_positive": args.negatives_per_positive,
            "train_max_positives": args.train_max_positives,
            "validation_max_positives": args.validation_max_positives,
            "validation_only": args.validation_only,
            "model_type": args.model_type,
            "direction": args.direction if args.model_type == "graphsage" else None,
            "hidden_dim": args.hidden_dim,
            "embedding_dim": args.embedding_dim, "decoder_hidden_dim": args.decoder_hidden_dim,
            "dropout": args.dropout, "seed": args.seed,
        },
        "best_epoch": best_epoch,
        "validation_best": best_val_report.as_dict(),
        "test": None if test_report is None else test_report.as_dict(),
        "history": history,
    }
    _atomic_save(args.output_dir / checkpoint_name, checkpoint)
    _atomic_json(args.output_dir / "metrics.json", report)
    history_columns = ["epoch", "train_loss_mean_over_transitions",
                       "roc_auc_sampled", "average_precision_sampled",
                       "precision_sampled", "recall_sampled", "f1_sampled",
                       "threshold_from_validation", "sampled_map_mixed_sources"]
    history_rows = [dict(epoch=h["epoch"],
                         train_loss_mean_over_transitions=h["train_loss_mean_over_transitions"],
                         **{key: h["val"].get(key) for key in history_columns[2:]})
                    for h in history]
    _atomic_csv(args.output_dir / "history.csv", history_columns, history_rows)
    if comparison_ref is not None:
        comparison_doc, columns, rows = _comparison(comparison_ref, best_val_report.as_dict())
        comparison_doc["models"]["features_only"]["best_epoch"] = best_epoch
        comparison_doc["training_budget"] = {
            "graphsage": {
                "epochs_max": comparison_ref["hyperparameters"].get("epochs_max"),
                "patience": comparison_ref["hyperparameters"].get("patience"),
            },
            "features_only": {
                "epochs_max": args.epochs,
                "patience": args.patience,
            },
            "note": (
                "Training budget can differ by architecture; same training/validation "
                "splits, sampling protocol, and shared optimization parameters are "
                "required. Checkpoints selected independently by validation AUC."
            ),
        }
        comparison_doc["parameter_counts"] = {
            "features_only": report["parameter_counts"],
            "graphsage": None,  # legacy metrics.json does not record parameter counts
        }
        _atomic_json(args.output_dir / "comparison_validation.json", comparison_doc)
        _atomic_csv(args.output_dir / "comparison_validation.csv", columns, rows)
        auc_difference = (best_val_report.roc_auc -
                          comparison_ref["validation_best"]["roc_auc_sampled"])
        print(f"[CONFRONTO] AUC baseline - GraphSAGE = {auc_difference:+.4f} "
              "(validation campionata)")
    output_names = [checkpoint_name, "metrics.json", "history.csv"]
    if comparison_ref is not None:
        output_names.extend(("comparison_validation.csv", "comparison_validation.json"))
    provenance = _provenance(args, model_type=args.model_type,
                             reference_report=args.compare_report)
    provenance["outputs_sha256"] = {
        name: _sha256(args.output_dir / name) for name in output_names
    }
    _atomic_json(args.output_dir / "run_manifest.json", provenance)
    for name in (checkpoint_name, "metrics.json", "history.csv", "run_manifest.json"):
        print(f"[SALVATO] {args.output_dir / name}")
    if comparison_ref is not None:
        print(f"[SALVATO] {args.output_dir / 'comparison_validation.csv'}")
        print(f"[SALVATO] {args.output_dir / 'comparison_validation.json'}")
    if args.validation_only:
        print("[COMPLETATO] Training esplorativo terminato: validation e checkpoint salvati; TEST NON LETTO")
    else:
        print("[COMPLETATO] Training terminato e checkpoint salvato")


# --- Expanding-window, rolling-origin retraining (explicit addition to TF1-derived trainer) ---
# Each stage creates a NEW randomly initialized network AND optimizer. After a
# snapshot has served as validation, its observed links may enter the training
# window of the next stage. The Jul-25 final test is NEVER opened here.

@dataclass(frozen=True)
class RollingStage:
    index: int
    name: str
    training: tuple[str, ...]
    validation: str | None


ROLLING_STAGES = (
    RollingStage(1, "stage_01_2023", TRAIN_TRANSITIONS[:1], TRAIN_TRANSITIONS[1]),
    RollingStage(2, "stage_02_2024", TRAIN_TRANSITIONS[:2], TRAIN_TRANSITIONS[2]),
    RollingStage(3, "stage_03_Jan-Jul_25", TRAIN_TRANSITIONS, VALIDATION_TRANSITION),
    RollingStage(4, "stage_04_final_refit", (*TRAIN_TRANSITIONS, VALIDATION_TRANSITION), None),
)


def _rolling_stage_folder(args: argparse.Namespace, stage: RollingStage) -> Path:
    return args.output_dir / args.model_type / stage.name


def _new_rolling_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    common = dict(input_dim=768, hidden_dim=args.hidden_dim,
                  embedding_dim=args.embedding_dim,
                  decoder_hidden_dim=args.decoder_hidden_dim, dropout=args.dropout)
    if args.model_type in ("graphsage", "graphsage_popularity"):
        return DirectedGraphSAGELinkPredictor(
            direction=args.direction, use_target_popularity=(args.model_type == "graphsage_popularity"),
            **common).to(device)
    if args.model_type == "features_only":
        return FeatureOnlyLinkPredictor(**common).to(device)
    raise ValueError(f"Tipo di modello sconosciuto: {args.model_type}")


def _model_fingerprint(model: nn.Module) -> str:
    """SHA-256 of exact initial weights, to demonstrate independent reinitialization."""
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _rolling_validate_flags(args: argparse.Namespace) -> None:
    if args.self_test or args.dry_run or args.smoke_test:
        raise ValueError("La modalita' rolling non si combina con i test legacy")
    if args.compare_report is not None:
        raise ValueError("--compare-report riguarda il training condiviso legacy, non il protocollo rolling")
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        raise ValueError("batch-size, epochs e patience devono essere >= 1")
    if args.seed < 0 or args.lr <= 0 or args.weight_decay < 0 or args.clip_grad < 0:
        raise ValueError("Seed o iperparametri di ottimizzazione non validi")
    if not (0 <= args.dropout < 1) or min(args.hidden_dim, args.embedding_dim, args.decoder_hidden_dim) < 1:
        raise ValueError("Dimensioni/dropout non validi")
    if args.negatives_per_positive < 1:
        raise ValueError("--negatives-per-positive deve essere >= 1")
    if args.model_type not in ("graphsage", "features_only", "graphsage_popularity"):
        raise ValueError("Tipo modello rolling sconosciuto")
    for name in ("train_max_positives", "validation_max_positives"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_','-')} deve essere positivo")
    if args.rolling_smoke_test and args.rolling_stage not in (None, "1"):
        raise ValueError("Lo smoke test rolling utilizza soltanto lo stage 1")
    if args.rolling_stage == "final" and args.rolling_smoke_test:
        raise ValueError("Il refit finale non ha uno smoke-test con validation")


def _rolling_preflight(args: argparse.Namespace, stages: list[RollingStage]) -> None:
    """Inspect ONLY allowed temporal metadata, never read final-test files."""
    for stage in stages:
        for period in (*stage.training, *((stage.validation,) if stage.validation else ())):
            meta_path = args.data_root / "transitions" / period / "metadata.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"Metadata della transizione assenti: {meta_path}")
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            _check_temporal_metadata(period, metadata)
        print(f"[ROLLING PRECHECK] {stage.name}: train={list(stage.training)}, "
              f"validation={stage.validation or 'NESSUNA (refit finale)'}")
    print("[GARANZIA] La transizione Jan-Jul_25__to__Jul_25 NON viene aperta")


def _rolling_hparams(args: argparse.Namespace) -> dict:
    return {
        "seed": args.seed, "negatives_per_positive": args.negatives_per_positive,
        "train_max_positives": args.train_max_positives,
        "validation_max_positives": args.validation_max_positives,
        "model_type": args.model_type, "direction": args.direction if args.model_type.startswith("graphsage") else None,
        "hidden_dim": args.hidden_dim, "embedding_dim": args.embedding_dim,
        "decoder_hidden_dim": args.decoder_hidden_dim, "dropout": args.dropout,
        "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "clip_grad": args.clip_grad,
        "epochs_max": args.epochs, "patience": args.patience,
    }


def _rolling_inputs_hashes(args: argparse.Namespace, stage: RollingStage) -> dict:
    files = ("inference-G.json", "inference-id_map.json", "inference-feats.npy",
             "positive_edges.edg", "metadata.json")
    # No later validation or held-out test is accessed, even for provenance.
    return {
        name: {filename: _sha256(args.data_root / "transitions" / name / filename)
               for filename in files}
        for name in (*stage.training, *((stage.validation,) if stage.validation else ()))
    }


def _rolling_manifest(args: argparse.Namespace, stage: RollingStage, initial_sha: str,
                      output_folder: Path, saved_filenames: list[str],
                      *, stage_3_reference: Path | None = None) -> dict:
    code_root = Path(__file__).resolve().parent
    code_names = ("aggregators.py", "models.py", "prediction.py", "minibatch.py",
                  "metrics.py", "supervised_train.py")
    return {
        "schema_version": 1,
        "protocol": "expanding_window_reinitialized_from_scratch",
        "stage": stage.index, "stage_name": stage.name,
        "training_transitions": list(stage.training),
        "validation_transition": stage.validation,
        "test_transition": "Jan-Jul_25__to__Jul_25",  # NAME ONLY: NEVER OPENED
        "test_labels_read": False,
        "initial_weights_sha256": initial_sha,
        "new_model_and_optimizer_per_stage": True,
        "hyperparameters": _rolling_hparams(args),
        "environment": {
            "python": sys.version.split()[0], "pytorch": torch.__version__,
            "numpy": np.__version__, "cuda_runtime": torch.version.cuda,
            "device": str(args.device), "determinism_note": "Seeds fixed; CUDA not guaranteed bitwise exact",
        },
        "input_sha256": _rolling_inputs_hashes(args, stage),
        "code_sha256": {name: _sha256(code_root / name) for name in code_names},
        "stage3_selection_reference_sha256": _sha256(stage_3_reference)
        if stage_3_reference else None,
        "output_sha256": {name: _sha256(output_folder / name) for name in saved_filenames},
    }


def _rolling_check_stage3_selection(args: argparse.Namespace) -> tuple[int, Path, dict]:
    path = _rolling_stage_folder(args, ROLLING_STAGES[2]) / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError("Prima del refit finale serve la validation stage 3: " + str(path))
    report = json.loads(path.read_text(encoding="utf-8"))
    protocol = report.get("rolling_protocol", {})
    if (protocol.get("stage") != 3 or
            protocol.get("training") != list(TRAIN_TRANSITIONS) or
            protocol.get("validation") != VALIDATION_TRANSITION or
            report.get("model_type") != args.model_type or report.get("test") is not None):
        raise ValueError("Il report stage 3 non documenta la validation rolling attesa")
    recorded = report.get("hyperparameters", {})
    current = _rolling_hparams(args)
    # Early stopping and maximum epochs are used ONLY in stage 3 selection.
    comparable = set(current) - {"epochs_max", "patience"}
    differences = {k: (recorded.get(k), current[k]) for k in comparable if recorded.get(k) != current[k]}
    if differences:
        raise ValueError(f"Refit finale non confrontabile con stage 3: {differences}")
    best_epoch = report.get("best_epoch")
    if type(best_epoch) is not int or best_epoch < 1:
        raise ValueError("best_epoch stage 3 assente o non valido")
    # Reject stale/tampered stage-3 results and altered data before final refit.
    provenance_file = path.parent / "run_manifest.json"
    if not provenance_file.is_file():
        raise FileNotFoundError(f"Manifest stage 3 mancante: {provenance_file}")
    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    if provenance.get("output_sha256", {}).get("metrics.json") != _sha256(path):
        raise ValueError("Il report stage 3 non coincide con il manifest firmato da SHA-256")
    expected_hashes = provenance.get("input_sha256")
    if expected_hashes != _rolling_inputs_hashes(args, ROLLING_STAGES[2]):
        raise ValueError("Gli input dei tre training/validation precedenti sono cambiati")
    return best_epoch, path, report


def _rolling_train_stage(args: argparse.Namespace, stage: RollingStage,
                         device: torch.device, *, smoke: bool = False) -> dict | None:
    """Train expanding history with freshly initialized parameters and optimizer.

    Stages 1-3: evaluate one strictly later validation transition.
    Stage 4: train first four transitions for fixed epochs chosen in stage 3;
             NEVER open the held-out test, no validation metrics on training data.
    """
    folder = _rolling_stage_folder(args, stage)
    if not smoke and not args.overwrite and folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output rolling presente: {folder}; usare nuova --output-dir (consigliato)")
    stage3_ref = None
    if stage.validation is None:
        epochs, stage3_ref, stage3_report = _rolling_check_stage3_selection(args)
        print(f"[REFIT] Epoche fissate dalla sola validation stage 3: {epochs}; "
              "nessuna valutazione durante il refit")
    else:
        epochs = 1 if smoke else args.epochs

    fix_seeds(args.seed)
    training_data = [_read(period, args.data_root) for period in stage.training]
    val_data = _read(stage.validation, args.data_root) if stage.validation else None
    scaler = FeatureScaler.fit(training_data)
    print(f"[SCALER] {scaler.examples:,} righe dai soli snapshot di training {list(stage.training)}")
    contexts = [prepare_context(d, scaler, device, args.direction, model_type=args.model_type)
                for d in training_data]
    validation_context = (prepare_context(val_data, scaler, device, args.direction, model_type=args.model_type)
                          if val_data is not None else None)
    validation_samples = (_sample(val_data, k=args.negatives_per_positive,
                                  seed=args.seed + 222222,
                                  max_positives=16 if smoke else args.validation_max_positives)
                          if val_data is not None else None)
    model = _new_rolling_model(args, device)
    init_sha = _model_fingerprint(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if optimizer.state_dict()["state"]:
        raise AssertionError("L'optimizer rolling non e' nuovo")
    print(f"[RESET] stage={stage.index}; nuovo modello e nuovo optimizer; "
          f"sha256(pesi iniziali)={init_sha[:16]}...")

    best_auc, best_epoch, best_threshold = -1.0, 0, None
    best_state: dict[str, Tensor] | None = None
    best_report = None
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        losses = []
        for i, context in enumerate(contexts):
            sampled = _sample(context.data, k=args.negatives_per_positive,
                              seed=args.seed + epoch * 1009 + i * 17,
                              max_positives=16 if smoke else args.train_max_positives)
            losses.append(train_one_context(model, optimizer, context, sampled,
                                            batch_size=args.batch_size,
                                            seed=args.seed + epoch * 997 + i,
                                            clip_grad=args.clip_grad))
        train_loss = float(np.mean(losses))
        if validation_context is None:
            history.append({"epoch": epoch, "train_loss_mean_over_transitions": train_loss})
            print(f"[ROLLING FINAL EPOCA {epoch:02d}/{epochs:02d}] loss={train_loss:.5f}; validation=N/A")
            continue
        scores = predict_probabilities(model, validation_context, validation_samples,
                                       batch_size=args.batch_size)
        y = validation_samples.labels.numpy()
        threshold = best_f1_threshold(y, scores)
        val_report = binary_evaluation(y, scores, threshold=threshold,
                                       source_indices=validation_samples.pairs[:, 0].numpy())
        history.append({"epoch": epoch, "train_loss_mean_over_transitions": train_loss,
                        "val": val_report.as_dict()})
        print(f"[ROLLING {stage.index} EPOCA {epoch:02d}/{epochs:02d}] "
              f"loss={train_loss:.5f}; val AUC={val_report.roc_auc:.4f}, "
              f"AP={val_report.average_precision_sampled:.4f}, "
              f"F1={val_report.f1:.4f}")
        if val_report.roc_auc > best_auc + 1e-7:
            best_auc, best_epoch, best_threshold = val_report.roc_auc, epoch, threshold
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_report = val_report
        elif epoch - best_epoch >= args.patience:
            print(f"[ROLLING EARLY STOPPING] stage {stage.index}; patience={args.patience}")
            break

    if smoke:
        print("[ROLLING SMOKE OK] Nessun checkpoint o report salvato; nessun test finale letto")
        return None

    if stage.validation is None:
        best_epoch = epochs
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        # The threshold from an earlier model is NOT carried over as calibrated.
        best_threshold = None
    if best_state is None or best_epoch < 1:
        raise RuntimeError("Lo stage rolling non ha prodotto un checkpoint")

    checkpoint_name = {"graphsage": "graphsage_mean_temporal.pt",
                       "graphsage_popularity": "graphsage_popularity_temporal.pt",
                       "features_only": "features_only_temporal.pt"}[args.model_type]
    # Stages 1-3 can be used as validation checkpoints; final refit is intentionally
    # marked as NOT validation-only compatible to prevent validation reuse.
    checkpoint = {
        "model_type": args.model_type, "model_state_dict": best_state,
        "normalizer_mean": scaler.mean, "normalizer_std": scaler.std,
        "normalizer_train_rows": scaler.examples,
        "model_config": {
            "input_dim": 768, "hidden_dim": args.hidden_dim, "embedding_dim": args.embedding_dim,
            "decoder_hidden_dim": args.decoder_hidden_dim,
            "direction": args.direction if args.model_type.startswith("graphsage") else None,
            "dropout": args.dropout, "model_type": args.model_type,
            "use_target_popularity": args.model_type == "graphsage_popularity",
            "target_popularity_definition": ("log1p(historical_target_indegree)"
                 if args.model_type == "graphsage_popularity" else None),
        },
        "training_transitions": list(stage.training),
        "validation_transition": stage.validation,
        "test_transition": TEST_TRANSITION,  # Name recorded, not loaded
        "best_epoch": best_epoch,
        "threshold_from_validation": best_threshold,
        "seed": args.seed,
        "rolling_stage": stage.index,
        "rolling_protocol": "expanding_window_from_scratch",
    }
    report = {
        "schema_version": 3, "model_type": args.model_type,
        "rolling_protocol": {
            "stage": stage.index, "stage_name": stage.name,
            "training": list(stage.training), "validation": stage.validation,
            "test": TEST_TRANSITION, "test_usage": "never opened",
            "reinitialized_model_and_optimizer": True,
            "scaler_fit_on_training_only": True,
            "no_future_edges_in_aggregation": True,
            "decoder_popularity_feature": (
                "log1p(target_indegree_from_transition_inference_graph_only)"
                if args.model_type == "graphsage_popularity" else None),
            "negative_sampling": "directed stratified; balanced 1:k; excludes target positive edges",
            "early_stopping": "validation sampled AUC" if stage.validation else "none: fixed epoch refit",
            "warning": "validation AP/AUC/F1 on sampled negatives, NOT candidate-complete ranking",
        },
        "hyperparameters": _rolling_hparams(args),
        "initial_weights_sha256": init_sha,
        "normalizer_train_rows": scaler.examples,
        "best_epoch": best_epoch,
        "validation_best": best_report.as_dict() if best_report is not None else None,
        "final_refit_epochs_selected_from_stage3": epochs if stage.validation is None else None,
        "test": None,
        "history": history,
    }
    folder.mkdir(parents=True, exist_ok=True)
    _atomic_save(folder / checkpoint_name, checkpoint)
    _atomic_json(folder / "metrics.json", report)
    if stage.validation:
        columns = ["epoch", "train_loss_mean_over_transitions", "roc_auc_sampled",
                   "average_precision_sampled", "precision_sampled", "recall_sampled",
                   "f1_sampled", "threshold_from_validation", "sampled_map_mixed_sources"]
        rows = [dict(epoch=h["epoch"], train_loss_mean_over_transitions=h["train_loss_mean_over_transitions"],
                     **{k: h["val"].get(k) for k in columns[2:]}) for h in history]
    else:
        columns = ["epoch", "train_loss_mean_over_transitions"]
        rows = history
    _atomic_csv(folder / "history.csv", columns, rows)
    saved = [checkpoint_name, "metrics.json", "history.csv"]
    _atomic_json(folder / "run_manifest.json", _rolling_manifest(
        args, stage, init_sha, folder, saved, stage_3_reference=stage3_ref))
    print(f"[ROLLING SAVED] {folder}; best_epoch={best_epoch}; "
          f"validation AUC={best_auc:.4f}" if stage.validation else
          f"[REFIT SAVED] {folder}; fixed_epochs={best_epoch}; TEST NON LETTO")
    return report


def _rolling_update_summary(args: argparse.Namespace) -> None:
    """Concise multi-stage table suitable for the academic report."""
    rows = []
    reference_hyperparameters = None
    for stage in ROLLING_STAGES:
        p = _rolling_stage_folder(args, stage) / "metrics.json"
        if not p.is_file():
            continue
        report = json.loads(p.read_text(encoding="utf-8"))
        if report.get("rolling_protocol", {}).get("stage") != stage.index:
            raise ValueError(f"Il report non corrisponde allo stage: {p}")
        hparams = report.get("hyperparameters")
        if reference_hyperparameters is None:
            reference_hyperparameters = hparams
        elif hparams != reference_hyperparameters:
            raise ValueError("Stage con iperparametri differenti: non creo un riepilogo "
                             f"fuorviante ({p}). Usare una nuova --output-dir")
        scores = report.get("validation_best") or {}
        rows.append({
            "stage": stage.index, "phase": stage.name,
            "training_transitions": " | ".join(stage.training),
            "validation_transition": stage.validation or "NONE_FINAL_REFIT",
            "training_snapshots": len(stage.training),
            "normalizer_rows": report["normalizer_train_rows"],
            "best_epoch": report["best_epoch"],
            "roc_auc_sampled": scores.get("roc_auc_sampled"),
            "average_precision_sampled": scores.get("average_precision_sampled"),
            "f1_sampled": scores.get("f1_sampled"),
            "test_used": False,
        })
    if rows:
        path = args.output_dir / args.model_type / "rolling_summary.csv"
        _atomic_csv(path, list(rows[0]), rows)
        print(f"[ROLLING SUMMARY] {path}")


def run_rolling(args: argparse.Namespace) -> None:
    _rolling_validate_flags(args)
    if args.rolling_smoke_test:
        stage_list = [ROLLING_STAGES[0]]
    elif args.rolling_stage == "final":
        stage_list = [ROLLING_STAGES[3]]
    elif args.rolling_stage in (None, "all"):
        stage_list = list(ROLLING_STAGES[:3])
    else:
        stage_list = [ROLLING_STAGES[int(args.rolling_stage) - 1]]
    if args.rolling_dry_run:
        _rolling_preflight(args, stage_list)
        print("[ROLLING DRY RUN OK] Solo metadata storici; zero training, zero output")
        return
    device = resolve_device(args.device)
    print(f"[ROLLING MODE] {args.model_type}; device={device}; seed={args.seed}; "
          "TRAIN+VALIDATION CRONOLOGICI; TEST FINALE SEMPRE ESCLUSO")
    # Guard ALL stage output folders *before* starting to avoid partial reruns.
    if not args.rolling_smoke_test and not args.overwrite:
        for stage in stage_list:
            folder = _rolling_stage_folder(args, stage)
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(f"Output stage gia' esistente: {folder}; usa una nuova --output-dir")
    for stage in stage_list:
        # In a multi-stage run, do not inspect later-stage metadata before this
        # stage has finished. Training stays strictly forward in time.
        _rolling_preflight(args, [stage])
        _rolling_train_stage(args, stage, device, smoke=args.rolling_smoke_test)
    if not args.rolling_smoke_test:
        _rolling_update_summary(args)
        print("[ROLLING COMPLETATO] Stage terminati; test finale NON aperto")

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--rolling-stage", choices=("1", "2", "3", "all", "final"), default=None,
                   help="Riaddestramento da zero: 1/2/3=stage cronologico, all=tre stage, final=refit dopo stage 3")
    p.add_argument("--rolling-smoke-test", action="store_true",
                   help="Solo stage 1, un'epoca e 16 positivi, nessun file creato")
    p.add_argument("--rolling-dry-run", action="store_true",
                   help="Controllo solo metadata dei periodi autorizzati, nessun training")
    p.add_argument("--model-type", choices=("graphsage", "features_only", "graphsage_popularity"), default="graphsage",
                   help="GraphSAGE, baseline testuale o GraphSAGE con prior di popolarita storica (solo rolling)")
    p.add_argument("--compare-report", type=Path, default=None,
                   help="metrics.json validation-only di GraphSAGE per confronto fair")
    p.add_argument("--self-test", action="store_true", help="Test unitario senza dati reali")
    p.add_argument("--dry-run", action="store_true", help="Controlla lo split da metadata.json; no training")
    p.add_argument("--smoke-test", action="store_true", help="Una epoca piccola, senza test e salvataggio")
    p.add_argument("--validation-only", action="store_true",
                   help="Addestra e salva solo validation: NON legge i file del test finale")
    p.add_argument("--validation-max-positives", type=int, default=None,
                   help="Limite di positivi validation per prove esplorative, seed fisso")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "processed" / "graphsage_temporal")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "training")
    p.add_argument("--overwrite", action="store_true", help="Sovrascrive i risultati di un training precedente")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--direction", choices=("inout", "undirected"), default="inout")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4096, help="Coppie per chunk del decoder, non post DistilBERT")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--decoder-hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--negatives-per-positive", type=int, default=1)
    p.add_argument("--train-max-positives", type=int, default=None,
                   help="Limita positivi train/epoca; non modifica validation/test")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if sum([args.self_test, args.dry_run, args.smoke_test]) > 1:
        p.error("Selezionare una sola tra --self-test, --dry-run, --smoke-test")
    if args.rolling_stage is not None or args.rolling_smoke_test or args.rolling_dry_run:
        run_rolling(args)
    else:
        run(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError, KeyError, FloatingPointError) as exc:
        raise SystemExit(f"[ERRORE supervised_train] {exc}") from exc
