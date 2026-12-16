# GraphSAGE for Temporal Link Prediction

A case study on inductive link prediction in a directed social network and the transfer of learned link-scoring models to synthetic users.

**Author:** Marco Angelo Lillo  
**Supervisor:** Francesco Benedetti

## Overview

The project investigates whether a model trained on an observed social graph can rank potential connections involving newly observed users. It combines cumulative textual representations with a direction-aware GraphSAGE encoder and a directed link decoder. The main experiments are:

- **Real-network prediction:** train on a cumulative snapshot, evaluate on the next snapshot, incorporate observed data, and retrain. An earlier transition-based experiment compares GraphSAGE with a historical destination-popularity variant.
- **Synthetic network generation:** transfer frozen real-network models to users with text but no observed links, comparing synthetic-only and mixed networks, progressive and single-block admission, and models trained through T5 or T6.
- **Feature and structural analysis:** examine semantic similarity, feature permutation, node coverage, degree concentration, reciprocity, communities and network overlap.

### Model architecture

Frozen `distilbert-base-cased` produces 768-dimensional post embeddings by attention-mask mean pooling of the last hidden state (maximum sequence length 512). Each user is represented by the mean of their available post embeddings. A feature standardizer is fitted on training data only.

The PyTorch GraphSAGE encoder uses two direction-aware mean-aggregation layers, combining self features and incoming/outgoing neighbor means, with 128-dimensional hidden and final representations. The encoder applies ReLU and L2 normalization. An ordered-pair MLP scores the concatenation of the source and destination embeddings, their absolute difference and element-wise product. In the popularity variant, `log(1 + historical destination in-degree)` is appended to the decoder input.

The main snapshot-based model learns from historical nodes temporarily isolated by masking their incident edges, with directed negative sampling (1:1). It does not use arrival edges for training or message passing. The default configuration is 40 epochs, seed 42, 20% node masking, AdamW (learning rate 0.001, weight decay 0.0001), dropout 0.1, gradient clipping at 1.0, and a training scoring chunk of 4,096 pairs. These are experimental defaults, not mandatory historical fingerprints.

## Repository structure

```text
GraphSAGETemporalLinkPrediction/
├── dataset/                         # Original real and synthetic inputs
├── graphsage/                       # Model, training, ranking and synthetic experiments
├── analyze_temporal_graphs.py       # Real graph audit
├── bert_encoding_temporal.py        # Real text encoding
├── prepare_graphsage_data.py        # Snapshot and transition conversion
├── prepare_synthetic_features.py    # Synthetic admission and text encoding
├── verify_embeddings.py             # Real embedding checks
├── verify_graphsage_conversion.py   # Bundle and temporal integrity checks
├── requirements.txt                 # Shared, version-pinned Python requirements
├── Dockerfile                       # CPU or CUDA 12.8 container
├── .dockerignore                    # Restricted build context
├── LICENSE.txt
└── README.md
```

The `graphsage/` package separates the model (`models`, `aggregators`, `prediction`), data handling (`minibatch`, `utils`), real experiments (`snapshot_batch`, `supervised_train`, `metrics`), and synthetic transfer, generation, extraction and analysis (`synthetic_*`).

`embeddings/`, `processed/` and `reports/` are generated locally and excluded from Git. A clean clone contains no trained models, embeddings or experimental reports. The following instructions regenerate them from the supplied data; no external archive of experimental artifacts is required. Intermediate documentation and report sources, if retained, are not runtime inputs.

## Data and temporal protocol

Each real snapshot directory contains `posts_current_snapshot.csv`, `posts_incremental.csv` and `social_network.edg`. The observed graph is cumulative, directed, deduplicated and free of self-loops.

| Snapshot | Dataset directory | Users | Directed edges | New posts |
|---|---|---:|---:|---:|
| T1 | `2016-2021` | 9,929 | 44,918 | 18,926 |
| T2 | `2022` | 14,548 | 116,023 | 13,108 |
| T3 | `2023` | 17,834 | 221,273 | 13,376 |
| T4 | `2024` | 20,198 | 342,751 | 13,400 |
| T5 | `Jan-Jul 25` | 23,512 | 704,282 | 44,878 |
| T6 | `Jul 25` | 27,002 | 820,909 | 78,857 |

There are 182,545 real posts in total. Snapshot labels refer to the supplied data directories; observations do not provide actual follow-event timestamps. At evaluation, arrival-period text is available, while newly observed edges are held out. The eligible directed candidate set excludes self-loops and old-to-old pairs. Only observed edges, never predicted edges, are incorporated into the next real training snapshot.

The three TSV files under `dataset/synthetic_snapshots/` contain 103,531 posts from the same 9,900 accounts. Seeded SHA-256 ordering (seed 42) partitions the accounts into three groups of 3,300. S1, S2 and S3 contain 3,300, 6,600 and 9,900 admitted users, respectively. Their features use cumulative text through the current batch, including pre-admission posts but excluding later posts. There is no synthetic edge ground truth.

## Installation

The reference experiments were run on Windows with Python 3.14.6 (standard CPython), PyTorch 2.11.0+cu128 (CUDA 12.8) and an NVIDIA GeForce RTX 5060 Laptop GPU. The shared `requirements.txt` pins the direct libraries and the encoder ecosystem to the recorded versions: Transformers 5.23.0, NumPy 2.5.5, SciPy 1.18.1, Pandas 3.1.1, NetworkX 3.7, Matplotlib 3.11.2 and their listed companion packages. Remaining transitive and platform-specific dependencies are resolved by pip; this is not a complete cross-platform lockfile. Record the resolved environment for each installation. The same requirements and experiment code are used for both backends.

### Option A — Native Python (Windows PowerShell)

Install standard 64-bit CPython 3.14.6 first. Clone the refactored branch while the pull request is open; after merging, omit `--branch cleaning-structure`. Work from the repository root.

```powershell
git clone --branch cleaning-structure https://github.com/MarcoLillx/GraphSAGETemporalLinkPrediction.git
cd GraphSAGETemporalLinkPrediction
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Install **one** of the following PyTorch builds. For an NVIDIA GPU and compatible driver (recommended for the full experiments):

```powershell
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Alternatively, for CPU-only Windows/Linux x86-64:

```powershell
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

Then install the shared dependencies and check the environment:

```powershell
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
New-Item -ItemType Directory -Force reports | Out-Null
python -m pip freeze | Set-Content -Encoding utf8 reports/environment.txt
```

For GPU experiments verify that CUDA is available. If it is not, check the installed wheel and NVIDIA driver before running the CUDA commands. CPU execution is supported: replace `--device cuda` with `--device cpu` in the following sections. Exhaustive ranking and embedding extraction can be very expensive on CPU. Linux users can use the same pip commands in a standard CPython 3.14.6 virtual environment (`source .venv/bin/activate`). Do not install the legacy TensorFlow dependencies.

### Option B — Docker (Linux containers)

Docker uses one `Dockerfile` and the same `requirements.txt` as native Python. The base image is `python:3.14.6-slim`; the build argument `TORCH_BACKEND` selects the official CPU or CUDA 12.8 wheel. The image contains the active source code and raw datasets, not `.venv`, embeddings, processed graphs or historical reports. Builds download dependencies and perform `pip check`, import checks, and two lightweight CPU self-tests. Build-time tests do not require a physical GPU.

On Windows, use Docker Desktop with the WSL 2 backend and Linux containers. GPU execution also requires a compatible NVIDIA driver with WSL GPU support. On Linux, configure the NVIDIA Container Toolkit for GPU access. See the [Docker GPU documentation](https://docs.docker.com/desktop/features/gpu/) and the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/). These commands target x86-64 systems; other platforms have not been validated.

From the repository root, build the image for the desired backend (there is no need to build both for normal use):

```powershell
docker build -t graphsage-temporal:cpu .
docker build --build-arg TORCH_BACKEND=cu128 -t graphsage-temporal:cuda .
```

Verify the installed backend. The GPU check performs an actual CUDA computation rather than merely checking the build label:

```powershell
docker run --rm graphsage-temporal:cpu python -c "import torch; assert torch.version.cuda is None; print(torch.__version__)"
docker run --rm --gpus all graphsage-temporal:cuda python -c "import torch; assert torch.cuda.is_available(); x=torch.ones(8,device='cuda'); assert x.sum().item()==8; print(torch.__version__,torch.cuda.get_device_name(0))"
```

For a fresh reproduction, run from a clean clone. Create the output directories on the host before mounting them, so files persist after the container exits. Do not mount historical Windows artifacts into a new Linux run; paths and environment fingerprints can differ.

```powershell
New-Item -ItemType Directory -Force embeddings,processed,reports | Out-Null
docker run --rm -it --gpus all --mount "type=bind,source=$($PWD.Path)\embeddings,target=/app/embeddings" --mount "type=bind,source=$($PWD.Path)\processed,target=/app/processed" --mount "type=bind,source=$($PWD.Path)\reports,target=/app/reports" --mount "type=volume,source=graphsage-hf-cache,target=/hf-cache" graphsage-temporal:cuda
```

For CPU, remove `--gpus all` and replace the image name with `graphsage-temporal:cpu`. Inside the container, the working directory is `/app`. Run the Python commands in the following sections exactly as documented (using `--device cpu` for the CPU image). The commands in the experiment sections are also valid in the Linux shell. The host-mounted output folders are shared by successive containers from this checkout; keep them separate for independent experiments. The named Hugging Face cache volume persists model downloads. Exit the shell with `exit`; the container is removed but the mounted files remain. Rebuild the image when source or dependency versions change, not when experimental hyperparameters change.

For a lightweight clean-clone acceptance check, run inside the selected container:

```bash
python -m pip check
python -m pip freeze > reports/environment.txt
python -m graphsage.snapshot_batch --self-test
python -m graphsage.synthetic_transfer --self-test
python bert_encoding_temporal.py --validate-only
python prepare_synthetic_features.py --audit-only
python bert_encoding_temporal.py --encoder-check --device cuda
```

Use `--device cpu` for the CPU image. The encoder check downloads the selected pretrained model if not already cached and records its identity in the terminal without generating dataset embeddings. The first actual encoding run also requires model access; `--local-files-only` is available after the required revision is cached. These checks establish dependency, input and encoder readiness, not full experimental reproduction. Complete sections 1–7 for the full run and compare the resulting measurements with the reference results below.

**Validation status (16 December 2026):** both the CPU and CUDA images were built successfully from a clean GitHub clone on Windows using Docker Desktop (Linux containers). Both builds passed dependency installation, `pip check`, import checks and the two build-time self-tests. PyTorch 2.11.0+cpu was verified without a CUDA runtime; PyTorch 2.11.0+cu128 was verified by an actual CUDA tensor computation on an NVIDIA GeForce RTX 5060 Laptop GPU. The CUDA image also passed real and synthetic dataset validation (182,545 real posts, 27,002 final real users; 103,531 synthetic posts, 9,900 synthetic users), DistilBERT loading and identity verification, and the reduced end-to-end real-network test below. No full CPU training run or full fresh reproduction of all reported experiments has been performed. Pinning direct dependency versions does not guarantee bitwise agreement across operating systems, devices, transitive dependency resolutions or upstream encoder revisions.

### Reduced end-to-end acceptance test (validated on CUDA)

In a clean checkout with empty output directories, start the container as shown above and run these commands inside `/app`. This test starts from raw data, uses only T1 and T2, and deliberately uses a different training configuration from the report. If the pretrained model is already cached, `--local-files-only` can be appended to the encoding command to avoid downloading it again.

```bash
python bert_encoding_temporal.py --through 2022 --device cuda
python verify_embeddings.py --through 2022
python prepare_graphsage_data.py --through 2022
python verify_graphsage_conversion.py --through 2022
python -m graphsage.snapshot_batch --train --stage 1 --epochs 2 --hidden-dim 64 --embedding-dim 64 --seed 123 --device cuda --output-dir reports/experiments/docker_check
python -m graphsage.snapshot_batch --evaluate --stage 1 --top-links 10000 --device cuda --output-dir reports/experiments/docker_check
```

The observed run generated 32,034 post embeddings from scratch, verified 768-dimensional float32 features and cumulative user means, and verified the first transition's 44,918 historical edges and 71,105 separately stored future positives with zero structural leakage. Training and evaluation completed with the non-default configuration; the evaluation reported MAP 0.00590579, random MAP 0.00256327 and 70 hits in the global Top-10,000. These values document a successful acceptance test, not a new reference experiment or an expected exact result on every machine. The evaluation output was saved under `reports/experiments/docker_check/stage_01_T1_to_T2/evaluation`. The test establishes operational reproducibility of the first real transition, not numerical reproduction of the complete case study. Use separate output directories for subsequent experiments; complete sections 1–7 for the full protocol.

## Reproduce the experiments

Run the following sections in order using a clean checkout of the refactored code. Section 3 is a complementary experiment and can be run separately after section 1; sections 4–7 do not depend on its outputs. All commands use the default directory layout; run each command separately and stop on errors. Keep the same code, inputs and runtime configuration throughout an execution. On an existing working copy, do not overwrite historical outputs: use distinct output directories for new experiments (see below), or a separate checkout when rebuilding all inputs. The `--help` option lists configurable paths and parameters.

### 1. Real text features and graph preparation

```powershell
python bert_encoding_temporal.py --validate-only
python bert_encoding_temporal.py --device cuda
python verify_embeddings.py
python analyze_temporal_graphs.py
python prepare_graphsage_data.py
python verify_graphsage_conversion.py
```

The encoder automatically resolves the selected model revision and records its identity in `embeddings/manifest.json`; no commit hash is required on the command line. The default model is `distilbert-base-cased`. The exact encoder revision originally used for real text was not independently established, so this is a fresh reproduction rather than a guarantee of byte-identical historical embeddings. For stricter version control, `--revision` optionally accepts a Hub branch, tag or commit, and `--encoder-check` inspects the resolved encoder without generating embeddings.

The encoder writes reusable checkpoints and cumulative user features in `embeddings/`. Conversion writes cumulative snapshots and arrival inference bundles under `processed/graphsage_temporal/`, including separate positive-edge files. The audit is useful for reporting but is not a required input to conversion.

### 2. Primary real-network experiment: snapshot-based training

Each of the five iterations initializes a fresh model, trains on T_i only, and evaluates on T_(i+1). The next iteration uses the observed cumulative graph already supplied by preprocessing. Use the fixed default training configuration and rank all eligible ordered pairs with a global Top-100,000 budget.

```powershell
python -m graphsage.snapshot_batch --dry-run
python -m graphsage.snapshot_batch --train --stage 1 --device cuda
python -m graphsage.snapshot_batch --evaluate --stage 1 --device cuda --network-properties
python -m graphsage.snapshot_batch --train --stage 2 --device cuda
python -m graphsage.snapshot_batch --evaluate --stage 2 --device cuda --network-properties
python -m graphsage.snapshot_batch --train --stage 3 --device cuda
python -m graphsage.snapshot_batch --evaluate --stage 3 --device cuda --network-properties
python -m graphsage.snapshot_batch --train --stage 4 --device cuda
python -m graphsage.snapshot_batch --evaluate --stage 4 --device cuda --network-properties
python -m graphsage.snapshot_batch --train --stage 5 --device cuda
python -m graphsage.snapshot_batch --evaluate --stage 5 --device cuda --network-properties --confirm-prior-test-exposed
```

The last flag acknowledges that T6 had previously been evaluated in the transition-based experiment. The batch comparison is retrospective, not a new independent blind holdout. Do not select training hyperparameters using arrival outcomes.

Each stage saves `training/` and `evaluation/` under `reports/snapshot_batch_alignment/stage_XX_Ti_to_Tj/`, including checkpoint, history, metrics, category results and ranked predictions. The stage 5 training checkpoint is also the T5 model used for synthetic controls.

### 3. Complementary real-network experiment: transition-based supervision

This experiment is separate from the primary batch protocol. Rolling stages 1–3 expand the historical training window and select the best epoch by sampled ROC-AUC on a strictly later validation transition. Stage 4 refits from scratch on the first four transitions using the stage 3 epoch budget, without consulting T6. The original selected budgets were 12 epochs for GraphSAGE and 13 for the popularity variant. A validation-only text-feature baseline (`--model-type features_only`) is also supported, but is not part of the final two-model comparison.

Use the historical development configuration (maximum 20 epochs, patience 5, seed 42, 10,000 sampled validation positives, no training-positive cap):

```powershell
python -m graphsage.supervised_train --rolling-stage all --model-type graphsage --epochs 20 --patience 5 --validation-max-positives 10000 --device cuda --output-dir reports/rolling_retrain
python -m graphsage.supervised_train --rolling-stage final --model-type graphsage --epochs 20 --patience 5 --validation-max-positives 10000 --device cuda --output-dir reports/rolling_retrain
python -m graphsage.supervised_train --rolling-stage all --model-type graphsage_popularity --epochs 20 --patience 5 --validation-max-positives 10000 --device cuda --output-dir reports/rolling_popularity
python -m graphsage.supervised_train --rolling-stage final --model-type graphsage_popularity --epochs 20 --patience 5 --validation-max-positives 10000 --device cuda --output-dir reports/rolling_popularity
```

Check the generated stage 3 metrics and final refit manifests. The validation sample size is explicit because it is not the CLI default. The recorded popularity run establishes this configuration; the same settings are used here for the corresponding GraphSAGE reproduction.

Preflight (checks both final refit checkpoints without reading final-test labels):

```powershell
python -m graphsage.metrics --test-preflight --graphsage-checkpoint reports/rolling_retrain/graphsage/stage_04_final_refit/graphsage_mean_temporal.pt --popularity-checkpoint reports/rolling_popularity/graphsage_popularity/stage_04_final_refit/graphsage_popularity_temporal.pt --max-sources 0 --top-links 100000 --network-properties --path-sources 32 --batch-size 8192 --device cuda --output-dir reports/final_test_holdout_retry_technical
```

After preflight succeeds, evaluate the frozen models:

```powershell
python -m graphsage.metrics --test-final --confirm-frozen-test --graphsage-checkpoint reports/rolling_retrain/graphsage/stage_04_final_refit/graphsage_mean_temporal.pt --popularity-checkpoint reports/rolling_popularity/graphsage_popularity/stage_04_final_refit/graphsage_popularity_temporal.pt --max-sources 0 --top-links 100000 --network-properties --path-sources 32 --batch-size 8192 --device cuda --output-dir reports/final_test_holdout_retry_technical
```

The historical 12/13 epoch counts are reference results, not required values. Preflight reads each checkpoint's adjacent final-refit manifest and the sibling stage-3 validation report and manifest. It verifies the recorded selection, hyperparameters, epoch history and training-input fingerprints automatically, without opening T6. Keep these records with the checkpoint; a standalone final checkpoint is insufficient for this validation. Any different valid seed or selected epoch count is supported. Evaluation settings must be chosen before test scoring; use a separate output directory for each experiment. The full fresh-run path is not yet validated across different environments.

### 4. Synthetic text features and real-only transfer training

Pass the real embedding manifest rather than a revision hash. Synthetic encoding automatically inherits its model name, resolved revision and maximum sequence length unless explicitly overridden; the loaded encoder identity must still match. This keeps both populations in the same feature space.

```powershell
python prepare_synthetic_features.py --audit-only
python prepare_synthetic_features.py --encode --device cuda --real-encoder-manifest embeddings/manifest.json
python -m graphsage.synthetic_transfer --verify-features --real-encoder-manifest embeddings/manifest.json
python -m graphsage.synthetic_transfer --train --device cuda
python -m graphsage.synthetic_transfer --verify-checkpoint
```

The transfer model trains from scratch on the full real T6 graph using the snapshot-based objective, without synthetic inputs. Its weights and fitted standardizer remain frozen during generation. Features are written to `embeddings/synthetic_snapshots/`; the checkpoint and history are written to `reports/synthetic_transfer/real_T6/training/`.

### 5. T6 progressive synthetic generation

For each admission stage, score eligible ordered pairs using the frozen model and current context. Scenario A permits synthetic-to-synthetic edges only; scenario B additionally permits real-to-synthetic and synthetic-to-real edges. Both retain observed real edges and their own previously generated edges. New users are initially isolated. Selected edges are added synchronously after scoring, not during scoring.

The edge budget for each candidate category is derived from the observed T6 density, `|E| / (|V| * (|V| - 1))`, using exact half-up rounding. Select the highest raw logits within each category with stable index-based tie breaking. Run A before B and progress from S1 to S3 within each scenario:

```powershell
python -m graphsage.synthetic_generation --verify-inputs
python -m graphsage.synthetic_generation --generate --scenario A --stage 1 --device cuda
python -m graphsage.synthetic_generation --generate --scenario A --stage 2 --device cuda
python -m graphsage.synthetic_generation --generate --scenario A --stage 3 --device cuda
python -m graphsage.synthetic_generation --generate --scenario B --stage 1 --device cuda
python -m graphsage.synthetic_generation --generate --scenario B --stage 2 --device cuda
python -m graphsage.synthetic_generation --generate --scenario B --stage 3 --device cuda
python -m graphsage.synthetic_extract --verify-only
python -m graphsage.synthetic_extract --extract
```

Stage archives and manifests are stored in `reports/synthetic_generation/`. The extractor writes node and edge CSVs for `A_synthetic`, `B_synthetic` and `B_mixed` in `reports/synthetic_networks/`.

### 6. Structural and feature analysis

```powershell
python -m graphsage.synthetic_analysis --analyze
python -m graphsage.synthetic_feature_analysis --analyze --device cuda
```

The first command measures topology and edge overlap. The second compares selected pairs against uniform and source-matched non-selected pairs, then permutes synthetic features within the same admission group (seeds 42, 43 and 44). The permutation study uses fixed panels of selected/non-selected pairs in S2 and S3, not full-candidate rankings. Neither command retrains a model or regenerates links.

The qualitative examples are selected automatically. Optional `--reciprocal-example SOURCE TARGET` and `--context-example SOURCE TARGET` arguments can reproduce particular examples when those pairs are present in the generated networks. The original example IDs should not be required for a new run.

Outputs: `reports/synthetic_analysis/` and `reports/synthetic_feature_analysis/`.

### 7. Control experiments and comparative analysis

Compare T5 and T6 frozen models under progressive and single-block admission. Use a common T6 density reference for all configurations; T5 inference uses only T5 real features, adjacency, weights and standardizer. Single-block admission uses complete S3 text, all synthetic users initially isolated, and matched total edge budgets obtained by summing the progressive category budgets. The synthetic-only selections in A are reused in B for the single-block controls.

The T6 progressive experiment was already generated in step 5. The remaining three configurations are:

```powershell
python -m graphsage.synthetic_control_experiments --verify-inputs --model T5
python -m graphsage.synthetic_control_experiments --verify-inputs --model T6
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode progressive --scenario A --stage 1 --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode progressive --scenario A --stage 2 --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode progressive --scenario A --stage 3 --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode progressive --scenario B --stage 1 --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode progressive --scenario B --stage 2 --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode progressive --scenario B --stage 3 --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode single-block --scenario A --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T5 --mode single-block --scenario B --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T6 --mode single-block --scenario A --device cuda
python -m graphsage.synthetic_control_experiments --generate --model T6 --mode single-block --scenario B --device cuda
python -m graphsage.synthetic_control_analysis --verify-only
python -m graphsage.synthetic_control_analysis --analyze
```

The final analysis verifies all 16 generation stages (six T6 progressive, six T5 progressive and four single-block), then produces 14 network metric records, coverage and overlap tables, score summaries and plots. Outputs: `reports/synthetic_control_experiments/` and `reports/synthetic_control_analysis/`.

## Running custom experiments

Reuse the existing real and synthetic feature bundles for changes to GraphSAGE training parameters. A different text encoder or sequence length requires regenerating the corresponding features and graph bundles in separate directories. Do not mix feature spaces. No source edits, revision hashes or dependency reinstallations are needed for ordinary hyperparameter changes within the same environment.

The snapshot-based trainer (`graphsage.snapshot_batch`) and the T6 transfer trainer (`graphsage.synthetic_transfer`) share the following options. Defaults reproduce the historical training configuration:

| Option | Default | Meaning |
|---|---:|---|
| `--epochs` | 40 | Fixed training epochs |
| `--seed` | 42 | Training and masking seed |
| `--lr` | 0.001 | AdamW learning rate |
| `--weight-decay` | 0.0001 | AdamW weight decay |
| `--mask-fraction` | 0.20 | Pseudo-new node fraction |
| `--clip-grad` | 1.0 | Gradient clipping norm |
| `--training-chunk` | 4096 | Pairs per training scoring chunk |
| `--hidden-dim` | 128 | First GraphSAGE layer width |
| `--embedding-dim` | 128 | Node embedding dimension |
| `--decoder-hidden-dim` | 128 | Link decoder hidden width |
| `--dropout` | 0.1 | Dropout probability |
| `--direction` | inout | `inout` or `undirected` neighborhood aggregation |
| `--negative-ratio` | 1 | Training negatives per positive |

The directed link decoder and edge eligibility remain directed even with undirected neighborhood aggregation. Input text features remain 768-dimensional. Training negative ratios do not alter the balanced evaluation diagnostic or the exhaustive ranking candidate space. The transition-based trainer uses `--negatives-per-positive` and `--batch-size` instead of `--negative-ratio` and `--training-chunk`.

For example, train and evaluate a smaller snapshot model without touching the historical outputs:

```powershell
python -m graphsage.snapshot_batch --train --stage 1 --epochs 20 --lr 0.0005 --hidden-dim 64 --embedding-dim 64 --decoder-hidden-dim 64 --dropout 0.2 --mask-fraction 0.3 --negative-ratio 2 --seed 123 --device cuda --output-dir reports/experiments/exp_01
python -m graphsage.snapshot_batch --evaluate --stage 1 --top-links 50000 --device cuda --output-dir reports/experiments/exp_01
```

Evaluation restores the recorded training configuration from the checkpoint. A changed global Top-K budget affects evaluation, not training. Use `--network-properties` when topology metrics are needed. The `--smoke-test` mode exercises a limited update without saving results. A different experiment should use a new output directory; do not overwrite an existing training or evaluation folder.

To transfer a new architecture to the synthetic network, train a new T6 checkpoint and point generation at its training directory:

```powershell
python -m graphsage.synthetic_transfer --train --epochs 20 --hidden-dim 64 --embedding-dim 64 --decoder-hidden-dim 64 --dropout 0.2 --seed 123 --device cuda --output-dir reports/experiments/exp_01/transfer
python -m graphsage.synthetic_generation --smoke-test --device cuda --training-dir reports/experiments/exp_01/transfer --output-dir reports/experiments/exp_01/generation
python -m graphsage.synthetic_generation --generate --scenario A --stage 1 --device cuda --training-dir reports/experiments/exp_01/transfer --output-dir reports/experiments/exp_01/generation
```

Repeat the stage/scenario order in section 5 using the same custom paths. For subsequent extraction and analysis, pass the matching `--generation-dir` and distinct `--output-dir`; for feature analysis pass the corresponding `--training-dir` and `--extraction-dir` too. For controls, train the desired T5 snapshot model (stage 5), then pass its `training/` directory with `--t5-training-dir` and the T6 directory with `--t6-training-dir`. Use separate control and analysis output directories. The density-based edge budget remains the defined experimental protocol, not a free architecture parameter.

For transition-based experiments, use identical training hyperparameters for stage 3 and final refit, with a new output root. The final budget is automatically selected from stage 3. Preflight and final evaluation accept positive `--top-links`, `--batch-size`, `--path-sources` and `--ks` values and a valid `--seed`; keep the same evaluation settings when comparing models. Full-source evaluation (`--max-sources 0`) and the topology protocol (`--network-properties`) remain required. Do not optimize against T6. The default values in section 3 reproduce the historical evaluation settings.

All provenance hashes are computed by the scripts and recorded in manifests. They are never required as manually supplied CLI values. The saved schema, input and weight checks protect experiment integrity. A fresh run may use new valid settings; resuming an incomplete run requires compatible inputs, code and environment. Use a stable environment and a fresh output directory instead of trying to combine incompatible cached artifacts.

## Reference results

These are historical measurements from the academic study, not expected values enforced by the main generation code.

### Real-network ranking

| Arrival snapshot | Snapshot-batch MAP | Random expected MAP | Top-100K observed hits |
|---|---:|---:|---:|
| T2 | 0.017433 | 0.002563 | 1,005 |
| T3 | 0.012559 | 0.003806 | 1,952 |
| T4 | 0.011863 | 0.005438 | 1,745 |
| T5 | 0.011327 | 0.005689 | 1,839 |
| T6 | 0.006039 | 0.003523 | 680 |

On T6 there are 176,290,370 eligible pairs and 116,627 observed additions. The transition-based comparison gives MAP 0.006695 (714 Top-100K hits) for GraphSAGE and MAP 0.010388 (1,671 hits) with destination popularity. Full MAP is macro-averaged over sources with at least one observed positive, ranking all eligible destinations. Sampled balanced ROC-AUC/AP/F1 are separate diagnostics, not estimates of population precision.

### Synthetic networks

All final synthetic-only networks contain 9,900 users and 110,344 generated edges. The mixed networks add 524,172 real–synthetic edges for T5 and 601,980 for T6, giving 1,338,798 and 1,533,233 total edges respectively (including observed real edges).

| Frozen model | Progressive A coverage | Progressive B coverage | Single-block A/B coverage |
|---|---:|---:|---:|
| T5 | 24.63% | 37.05% | 30.90% |
| T6 | 37.92% | 20.46% | 16.52% |

Coverage is the proportion of non-isolated synthetic users in the synthetic-only projection. Synthetic reciprocity exceeds 90% in all configurations, compared with about 42% in the real graphs. Density matching alone therefore does not imply structural fidelity. Feature permutation and same-pair comparisons indicate sensitivity to text and neighborhood context, not a causal explanation of individual links.

## Verification and reproducibility

For lightweight checks before a full run:

```powershell
python -m compileall -q graphsage
python prepare_synthetic_features.py --self-test
python -m graphsage.supervised_train --self-test
python -m graphsage.metrics --self-test
python -m graphsage.snapshot_batch --self-test
python -m graphsage.synthetic_transfer --self-test
python -m graphsage.synthetic_generation --self-test
python -m graphsage.synthetic_analysis --self-test
python -m graphsage.synthetic_feature_analysis --self-test
python -m graphsage.synthetic_control_experiments --self-test
python -m graphsage.synthetic_control_analysis --self-test
```

Additional module self-tests are available in `models`, `minibatch` and `utils`. After preparing inputs, `--smoke-test` on the training/generation modules or `--smoke` on synthetic feature preparation exercises a limited computation without writing full results. The `--verify-*` modes check already generated artifacts; they do not reproduce the experiments themselves.

Each new run records input, output and source fingerprints where applicable. These identify the run and detect incompatible artifacts rather than require the original historical hashes. Never change code midway through a run or mix checkpoints and manifests from different executions. Only load trusted local project artifacts, particularly pickle files and model checkpoints.

The Git tag `experimental-reference-v1` preserves the implementation used for the reported experiments (commit `2a47bb7`). It does **not** contain the ignored historical outputs. The subsequent refactoring passed 12 module self-tests and six historical artifact checks, including all 16 generation stages. A separate local comparison passed 44 checks: 35 of 38 file comparisons were byte-identical, the other three matched by content within the specified tolerance, and six manifest checks passed. The largest observed absolute floating-point difference in the permutation CSVs was approximately 1.43e-6 (absolute tolerance 1e-5, relative tolerance 1e-6).

The additional configurability update passed CPU self-tests, a default 40-epoch equality test on a small graph, and small-graph training, ranking, transfer and control-generation tests with a non-default architecture and seed. Encoder-manifest inheritance was tested using simulated encoder outputs, not a fresh DistilBERT download. These checks and the earlier regression checks demonstrate consistency of the tested paths and compared artifacts. They do not establish bitwise equality after fresh embedding extraction, training and exhaustive scoring. Different model revisions, library versions, hardware and floating-point reduction order can affect results, especially near Top-K boundaries. Both Docker backends have now passed clean-clone builds and runtime backend checks. The reduced real-network pipeline described in the Docker section also completed on CUDA, including fresh encoding, graph preparation, training and evaluation. The complete real-network and synthetic protocols have not been rerun from scratch in Docker; CPU validation is limited to the successful build, its built-in checks and the runtime backend check. The image records its resolved package environment at `/opt/graphsage-environment.txt`; copy or record that environment with the experimental outputs.

## Scientific limitations

- Temporal ordering is reconstructed from cumulative observations; actual follow-event timestamps are unavailable.
- Arrival text is available at inference, so this is not prediction before the arrival period. Masked historical users are only a proxy for new users.
- T6 has been evaluated previously; the retrospective comparison is not an independent blind test. Do not tune on its outcomes.
- Synthetic edges have no ground-truth labels; selected pairs and non-selected pairs are not true positive/negative labels. Sigmoid scores are not calibrated edge probabilities.
- Progressive versus single-block admission changes text availability, context evolution and budget allocation. T5 versus T6 changes the training data, weights, scaler and initial graph. The controls are comparative rather than isolated causal interventions.

## References and attribution

This project adapts the GraphSAGE approach and the original [GraphSAGE repository](https://github.com/williamleif/GraphSAGE) by William L. Hamilton and collaborators. The original text-encoding script provided for the case study was adapted into the temporal encoding pipeline. See `LICENSE.txt` for the retained license.

- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216). NeurIPS.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108).
- Liben-Nowell, D., & Kleinberg, J. (2007). The link-prediction problem for social networks. JASIST.
- Poursafaei, F., Huang, S., Pelrine, K., & Rabbany, R. (2022). [Towards Better Evaluation for Dynamic Link Prediction](https://arxiv.org/abs/2207.10128). NeurIPS.
- Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). [Fast unfolding of communities in large networks](https://doi.org/10.1088/1742-5468/2008/10/P10008). JSTAT.
