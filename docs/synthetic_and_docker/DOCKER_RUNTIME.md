# Docker runtime for the adapted GraphSAGE project

## Scope

The upstream README offers Docker as a way to reproduce the original TensorFlow environment. The original Dockerfiles use TensorFlow 1.3.0 and NetworkX 1.11; these are not the runtime of the adapted PyTorch project. Preserve the upstream Dockerfiles in Git (or in the legacy directory) and retain the original README and citation. The new root Dockerfiles provide CPU and CUDA 12.8 Linux runtimes. They do not change the trained models, the final test protocol, or the real-data reports.

The initial container configuration pins torch 2.11.0 and NumPy 2.5.5, as recorded in the real experiment. The Python base uses the 3.14 release series and the remaining direct dependencies use version ranges pending inventory of the original host environment. These are **provisional recipes, not a fully locked or independently reproduced environment**. The build records the resolved Python packages at `/opt/container-requirements.lock.txt`. Capture that lock and the image ID/digest after a successful build. Do not equate Linux and Windows numerical reproducibility. The CUDA image uses the PyTorch CUDA 12.8 wheel index; a suitable host NVIDIA driver and working Docker Desktop WSL 2 backend are required. No host CUDA Toolkit installation is needed for these wheel-based images.

The build only copies the adapted package and the explicitly listed preprocessing/audit scripts. The allowlisted `.dockerignore` excludes data, embeddings, checkpoints, report outputs, `.git`, `.venv`, and other local material. If a `.dockerignore` already exists, merge carefully and retain these exclusions. The images run as the default container user; do not mount untrusted host directories or mount the project root read-write. No LaTeX toolchain, Jupyter service, or legacy TensorFlow environment is included.

## Windows preflight

Start Docker Desktop, select Linux containers with the WSL 2 backend, and run these commands from PowerShell in the project root:

```powershell
docker version
docker info --format '{{.OSType}}'
wsl -l -v
nvidia-smi
python -m pip show torch numpy pandas networkx matplotlib transformers tqdm tokenizers huggingface-hub safetensors
```

The daemon must be reachable and OSType must be `linux`. If Docker Desktop is not installed, see the official Windows installation and GPU support documentation below. WSL integration requirements depend on the host setup; update WSL if needed. No Docker installation or local configuration change is performed by this package.

## Build and smoke-test

```powershell
docker build -t graphsage-temporal:cpu .
docker run --rm graphsage-temporal:cpu python -m graphsage.models --self-test
docker build -t graphsage-temporal:gpu -f Dockerfile.gpu .
docker run --rm --gpus all graphsage-temporal:gpu python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); x=torch.ones(3,device='cuda'); print(x.sum().item())"
```

Both builds execute the existing models, metrics, and training self-tests on CPU without loading a real dataset or checkpoint. The last command checks a CUDA tensor operation, not merely device visibility. GPU access is not necessary during image build. After a successful build, use these commands to capture the environment and image identity:

```powershell
docker run --rm graphsage-temporal:gpu cat /opt/container-requirements.lock.txt
docker image inspect graphsage-temporal:gpu --format '{{.Id}} {{json .RepoDigests}}'
```

## Audit synthetic inputs inside a container

Run from the project root. This command attaches only the synthetic input directory as read-only. The audit prints aggregate metadata and does not create files unless `--output` is supplied.

```powershell
docker run --rm --mount "type=bind,source=$($PWD.Path)\dataset\synthetic_snapshots,target=/app/dataset/synthetic_snapshots,readonly" graphsage-temporal:cpu python audit_synthetic_snapshots.py
```

If the original TSVs are stored elsewhere, pass their actual folder via `--dataset-dir` on the host or change the mount source. For local output outside Docker:

```powershell
python .\audit_synthetic_snapshots.py --output .\reports\synthetic_audit\audit.json
```

The optional JSON output refuses to overwrite an existing report. It contains hashes and aggregate counts, never account IDs or post content. The package does not implement synthetic graph generation yet. For future inference, mount the processed historical graph and frozen checkpoint read-only, use a separate writable synthetic output directory, and use a named Hugging Face cache volume if required. Do not mount real reports as writable output. No final real-data test is required or permitted by these smoke-test instructions.

## Validation status

The audit was executed against all three supplied TSVs. Existing model, metrics and training self-tests were run in a separate CPU Python environment with the supplied adapted source. Docker builds and GPU passthrough must still be validated on the Windows host: no Docker daemon or CUDA device is available in the preparation environment. A successful CPU self-test is not evidence that the container build or CUDA execution has succeeded.

## Official references

- Docker Desktop Windows install: https://docs.docker.com/desktop/setup/install/windows-install/
- GPU support: https://docs.docker.com/desktop/features/gpu/
- PyTorch release-specific installation: https://pytorch.org/get-started/previous-versions/
- Build context: https://docs.docker.com/build/concepts/context/
- Read-only bind mounts: https://docs.docker.com/engine/storage/bind-mounts/
