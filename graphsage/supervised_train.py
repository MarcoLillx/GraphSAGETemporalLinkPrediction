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

Esempi:
  python -m graphsage.supervised_train --self-test
  python -m graphsage.supervised_train --dry-run
  python -m graphsage.supervised_train --smoke-test --device cuda
  python -m graphsage.supervised_train --validation-only --device cuda --epochs 5 --train-max-positives 15000 --validation-max-positives 10000
  python -m graphsage.supervised_train --device cuda --epochs 20 --patience 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .aggregators import MeanNeighborhoods, build_mean_neighborhoods
from .metrics import best_f1_threshold, binary_evaluation
from .minibatch import SampledPairs, TransitionPairs, load_transition, sample_directed_negatives
from .models import DirectedGraphSAGELinkPredictor, PROJECT_ROOT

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
    neighborhoods: MeanNeighborhoods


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
                    device: torch.device, direction: str) -> RuntimeContext:
    features = scaler.transform(data.bundle.x).to(device=device)
    neighborhoods = build_mean_neighborhoods(
        data.bundle.edge_index, data.bundle.num_nodes, direction=direction, device=device
    )
    return RuntimeContext(data, features, neighborhoods)


def train_one_context(model: DirectedGraphSAGELinkPredictor,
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
        logits = model.score_logits(z_for_decoder, pairs)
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
def predict_probabilities(model: DirectedGraphSAGELinkPredictor,
                          context: RuntimeContext, examples: SampledPairs,
                          *, batch_size: int) -> np.ndarray:
    model.eval()
    z = model.encode(context.features, context.neighborhoods)
    n = len(examples.labels)
    scores = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        pairs = examples.pairs[start:end].to(z.device)
        logits = model.score_logits(z, pairs)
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
    print("[OK] Self-test training: scaler train-only, backward a chunk, forward, gradienti, metriche")


def run(args: argparse.Namespace) -> None:
    if args.self_test:
        _self_test()
        print("[COMPLETATO] Self-test senza dataset e senza scrittura di file")
        return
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

    if any(dim < 1 for dim in (args.hidden_dim, args.embedding_dim, args.decoder_hidden_dim)):
        raise ValueError("Le dimensioni del modello devono essere >= 1")
    if not args.smoke_test and not args.overwrite:
        for path in (args.output_dir / "graphsage_mean_temporal.pt", args.output_dir / "metrics.json"):
            if path.exists():
                raise FileExistsError(f"Output gia' presente: {path}. Usare --output-dir diverso oppure --overwrite")
    fix_seeds(args.seed)
    device = resolve_device(args.device)
    print(f"[INFO] Device: {device}; seed={args.seed}; direzione={args.direction}")
    training_names = TRAIN_TRANSITIONS[:1] if args.smoke_test else TRAIN_TRANSITIONS
    training_data = [_read(name, args.data_root) for name in training_names]
    validation_data = _read(VALIDATION_TRANSITION, args.data_root)
    # The TEST transition is intentionally NOT loaded before model selection.
    scaler = FeatureScaler.fit(training_data)
    print(f"[OK] Standardizzazione: {scaler.examples:,} righe di feature SOLO training")
    train_contexts = [prepare_context(data, scaler, device, args.direction)
                      for data in training_data]
    validation_context = prepare_context(validation_data, scaler, device, args.direction)
    validation_samples = _sample(
        validation_data, k=args.negatives_per_positive,
        seed=args.seed + 222222,
        max_positives=64 if args.smoke_test else args.validation_max_positives,
    )
    model = DirectedGraphSAGELinkPredictor(
        input_dim=768, hidden_dim=args.hidden_dim, embedding_dim=args.embedding_dim,
        decoder_hidden_dim=args.decoder_hidden_dim, direction=args.direction,
        dropout=args.dropout,
    ).to(device)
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
        test_context = prepare_context(test_data, scaler, device, args.direction)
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
        "model_state_dict": best_state,
        "normalizer_mean": scaler.mean,
        "normalizer_std": scaler.std,
        "normalizer_train_rows": scaler.examples,
        "model_config": {
            "input_dim": 768, "hidden_dim": args.hidden_dim,
            "embedding_dim": args.embedding_dim,
            "decoder_hidden_dim": args.decoder_hidden_dim,
            "direction": args.direction, "dropout": args.dropout,
        },
        "training_transitions": list(TRAIN_TRANSITIONS),
        "validation_transition": VALIDATION_TRANSITION,
        "test_transition": TEST_TRANSITION,
        "best_epoch": best_epoch,
        "threshold_from_validation": best_threshold,
        "seed": args.seed,
    }
    report = {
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
            "direction": args.direction, "hidden_dim": args.hidden_dim,
            "embedding_dim": args.embedding_dim, "decoder_hidden_dim": args.decoder_hidden_dim,
            "dropout": args.dropout, "seed": args.seed,
        },
        "best_epoch": best_epoch,
        "validation_best": best_val_report.as_dict(),
        "test": None if test_report is None else test_report.as_dict(),
        "history": history,
    }
    _atomic_save(args.output_dir / "graphsage_mean_temporal.pt", checkpoint)
    _atomic_json(args.output_dir / "metrics.json", report)
    print(f"[SALVATO] {args.output_dir / 'graphsage_mean_temporal.pt'}")
    print(f"[SALVATO] {args.output_dir / 'metrics.json'}")
    if args.validation_only:
        print("[COMPLETATO] Training esplorativo terminato: validation e checkpoint salvati; TEST NON LETTO")
    else:
        print("[COMPLETATO] Training terminato e checkpoint salvato")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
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
    run(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError, KeyError, FloatingPointError) as exc:
        raise SystemExit(f"[ERRORE supervised_train] {exc}") from exc
