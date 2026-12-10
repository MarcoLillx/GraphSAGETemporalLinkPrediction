# Step 20B — Snapshot-only batch protocol

## Purpose and status

This is a separate retrospective protocol-alignment experiment. The instructor's batch schedule requires learning from the cumulative graph at T_i, predicting the next snapshot, measuring performance, merging the observed data, and retraining from scratch. The earlier transition-trained experiment and its reports must remain unchanged. The T6 labels and earlier T6 results have already been exposed in that experiment, so the new T6 evaluation must not be described as a fresh independent blind holdout. This adjustment is motivated by the instructor's slide, not by an attempt to improve T6 metrics.

Docker and synthetic network generation are outside this step. No synthetic TSV files are read.

## Schedule

| Iteration | Training graph | Evaluation transition |
|---|---|---|
| 1 | T1 (2016–2021) | T1 → T2 (2022) |
| 2 | T2 (2022) | T2 → T3 (2023) |
| 3 | T3 (2023) | T3 → T4 (2024) |
| 4 | T4 (January–December 2024) | T4 → T5 (January–June 2025) |
| 5 | T5 (January–June 2025) | T5 → T6 (July 1–August 2, 2025) |

Each named training graph is the complete cumulative observation, not an isolated annual batch. Its edges and features already incorporate the preceding observations. The merge is thus represented by selecting the next observed cumulative graph; predicted links are never added to real training labels. Evaluation verifies that the observed arrival graph equals historical edges plus the supplied positive differences, and that its feature rows match the inference bundle.

## Snapshot-local supervision

Let G_i=(V_i,E_i) be the current cumulative graph and X_i its features. Sample 20% of vertices uniformly without replacement, independently of their degree or future membership, to form a pseudo-new cohort M. Hide every edge incident to M. The remaining graph is used for message passing; the hidden edges are the positive labels. Negatives are unique directed nonedges of G_i involving at least one masked node, sampled in the existing category-stratified 1:1 scheme. Self-loops are excluded. Both old-to-new and new-to-old directions, and new-to-new pairs, are supported. Each epoch uses a new deterministic mask and negative sample. An edge may be observed in one training epoch and hidden in another; it is never present in its own masked context. This is a simulated cold-start objective on the current snapshot, not genuine earlier timestamps or independent within-snapshot validation. At evaluation restore the complete observed G_i, add the arrival nodes as isolated vertices, and use the same arrival-feature convention as the earlier study. No future edges enter the encoder.

## Fixed configuration (declared before the new runs)

- Directed GraphSAGE mean encoder (incoming/outgoing means); two 128-dimensional layers, 768-dimensional input; ordered MLP decoder (128 hidden units); dropout 0.1. No popularity feature in this initial alignment experiment.
- Standardization fitted on all rows of the single cumulative training snapshot only; no next-snapshot rows.
- Seed 42; fresh model and AdamW optimizer each stage. 40 epochs, one full-graph update per epoch, 20% node masking. LR 0.001, weight decay 0.0001, clipping 1.0, decoder chunk size 4,096. All masked positives in normal training. These are explicit methodological choices, not instructor-prescribed hyperparameters or claims of convergence. No early stopping or next-snapshot selection.
- Complete eligible-destination rankings for every source; MAP over positive sources, MAP@10/50/100, macro precision/recall, analytical expected random MAP, exact global Top-100,000 (or all candidates if fewer), global precision/recall/F1 and category-specific rankings. Candidate scoring uses 8,192-pair chunks. Sampled binary diagnostics use up to 10,000 positives and equally many negatives, fixed sigmoid threshold 0.5. Topological analysis is optional, recommended at every stage (32 BFS sources). Scores are not calibrated probabilities. Fixed Top-K may differ from the observed edge count.

## Usage

Copy `graphsage/snapshot_batch.py` into the existing modern PyTorch package and this note into `docs/`. Do not replace previous modules. From the project root:

```powershell
python -m graphsage.snapshot_batch --self-test
python -m graphsage.snapshot_batch --dry-run
python -m graphsage.snapshot_batch --smoke-test --device cuda
python -m graphsage.snapshot_batch --train --stage 1 --device cuda
python -m graphsage.snapshot_batch --evaluate --stage 1 --device cuda --network-properties
```

Self-test uses a tiny artificial graph in memory, not the supplied synthetic dataset. Dry-run prints the plan without reading data. Smoke-test reads only T1, runs one update using up to 128 positives, and saves nothing. Real training writes a frozen checkpoint, history and manifest before evaluation opens T2. Run the other stages in order after the first stage has been verified, with the same configuration. Stage 5 evaluation additionally requires `--confirm-prior-test-exposed` to acknowledge earlier T6 access. Outputs are isolated under `reports/snapshot_batch_alignment/stage_XX_Ti_to_Tj/`. Completed training/evaluation folders cannot be overwritten; use a different output root for documented technical retries.

## Verification and limitations

The existing six inference/evaluation modules match the SHA-256 values recorded in the earlier held-out evaluation manifest. The new module reuses the current PyTorch encoder/decoder, feature scaler, optimizer-step routine, directed negative sampler, ranking functions and graph utilities without modifying them. Local CPU checks passed: exact masking and negative exclusion, deterministic masks, gradient update, exhaustive Top-K equality on a tiny graph, complete 40-epoch training with T2 absent, checkpoint reload, evaluation, category coverage, topology, CSV/JSON generation, overwrite refusal and T6 acknowledgement guard. Existing metric and training self-tests also passed. Local testing used PyTorch 2.10.0+cpu; the user's Windows/CUDA environment and actual cumulative datasets still require verification. No real-data performance is claimed for this new protocol. A 40-epoch fixed budget is not a guarantee of convergence, and random node masking may not reproduce the true arrival distribution. Prior test exposure, absent follow timestamps and conditional availability of arrival-period text remain limitations.
