# Synthetic social-network generation — Step 21.1

## Scope
This step prepares user admission and raw textual node features only. It does not generate edges, fit GraphSAGE, fit a feature scaler, modify the real-data experiment, or configure Docker. The three original TSV files are read-only. The synthetic user schedule is a modelling choice, not a reconstruction of actual arrival dates. It must remain distinct from the real-data evaluation.

## Inputs and policy
The supplied inputs contain identical account sets (9,900 accounts in each of three post batches) and 103,531 distinct post IDs. Input labels are checked against batch indices 0, 1 and 2. Only account ID, post ID, content and batch number are used. Synthetic identifiers use a separate `synthetic:` namespace. The deterministic assignment sorts account IDs by SHA256 of `42:<account_id>` (with the account ID as a tie-breaker), then divides the ordered list into three equal groups. No profile attributes or model results determine the assignment. Original account identifiers are retained locally in the assignment file only.

At synthetic snapshot S1, S2 or S3, the first one, two or three groups are admitted. Each admitted user is represented by the mean of all their posts available through the current batch, including text from before simulated admission. Later batches are excluded. Every unique post is encoded once and cached in atomic blocks. Feature sums use float64 accumulation; exported vectors are float32. Reuse the real-data helper `bert_encoding_temporal.py` for frozen `distilbert-base-cased`, attention-mask-aware mean pooling, 768 features and a maximum of 512 tokens. Raw features are not standardized until a transfer model and its scaler are chosen. The old real-data encoder revision was not recorded; using the same model identifier and pooling is not proof of identical pretrained weights. The new encoder revision (where available), weights fingerprint, tokenizer vocabulary fingerprint and software versions are recorded. Resume requires the same manifest, encoder and batching settings. Run only one writer at a time.

## Commands (PowerShell, project root, existing virtual environment)
Copy `prepare_synthetic_features.py` to the project root and the two documentation files to `docs/`. Do not replace existing modules. The default inputs are in `dataset/synthetic_snapshots/`; use `--dataset-dir` if the location differs.

```powershell
python prepare_synthetic_features.py --self-test
python prepare_synthetic_features.py --audit-only
python prepare_synthetic_features.py --prepare
python prepare_synthetic_features.py --smoke --device cuda
python prepare_synthetic_features.py --encode --device cuda
```

The self-test uses artificial vectors, not DistilBERT. The audit is read-only. Preparation writes the assignment and plan but loads no encoder. Smoke encodes 16 posts per batch without saving output. Full encoding writes to `embeddings/synthetic_snapshots/`. If interrupted, repeat the identical encode command after closing the previous process; validated blocks are reused. Do not mix outputs from changed inputs, encoder, device or batching configuration; use a new dedicated `--output-dir` if needed. If memory is insufficient during smoke, reduce `--batch-size` before starting the full encoding. Do not launch two encoders into the same output directory.

## Outputs
- `admission_plan.json`: input hashes, assignment policy and expected aggregate counts.
- `user_assignment.csv`: private mapping from original accounts to synthetic IDs and admission snapshot.
- `encoder_manifest.json`: actual encoder fingerprints and configuration.
- `post_cache/`: per-batch blocks containing post IDs and raw vectors.
- `synthetic_features_S1.npz`, `synthetic_features_S2.npz`, `synthetic_features_S3.npz`: aligned arrays `node_ids`, `features`, `post_counts`, with shapes (3300,768), (6600,768), (9900,768) for features.
- `manifest.json`: completed output hashes, counts and dimensions; no graph-generation claim.

Keep the original IDs and embeddings locally. For review, share the terminal output and aggregate JSON manifests only; the raw cache and assignment are not required. A complete manifest is required before proceeding to graph generation.

## Verification and next decisions
Verified locally against the original TSV files: row counts, distinct post IDs, identical account sets, deterministic grouping and expected contributing post counts. Tested cumulative aggregation on a small fixture and on all 103,531 actual rows using artificial vectors, with independent per-user counts and means. Real neural encoding and CUDA execution were not tested in this environment. No real-data model was trained or loaded. The full transfer checkpoint, generation budgets, selection rule and any pseudo-label retraining are still to be decided before generating edges. A natural candidate is a fresh snapshot-only GraphSAGE fit on all observed real data (T6), followed by a frozen generation baseline; this is a proposal, not a requirement or a new independent test. Synthetic-only edges must be explicitly supported by the selection policy, as unrestricted global ranking selected no new-to-new links in the real-data batch experiment. No synthetic link accuracy metrics are possible without independent labels. Docker remains a final reproducibility step.
