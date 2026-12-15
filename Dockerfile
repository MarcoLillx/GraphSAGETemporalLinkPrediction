FROM python:3.14.6-slim

# Use cpu (default) or cu128. Both use the same Python requirements.
ARG TORCH_BACKEND=cpu
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    HF_HOME=/hf-cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN case "$TORCH_BACKEND" in cpu|cu128) ;; *) echo 'TORCH_BACKEND must be cpu or cu128' >&2; exit 1 ;; esac \
    && python -m pip install --no-cache-dir --index-url "https://download.pytorch.org/whl/${TORCH_BACKEND}" "torch==2.11.0+${TORCH_BACKEND}" \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check \
    && python -c "import torch, numpy, pandas, scipy, networkx, matplotlib, tqdm, transformers; from transformers import DistilBertTokenizer, DistilBertModel; assert torch.__version__ == '2.11.0+${TORCH_BACKEND}', torch.__version__; print('Torch:', torch.__version__, 'CUDA build:', torch.version.cuda)" \
    && python -m pip freeze > /opt/graphsage-environment.txt

# Include only inputs and the active experiment implementation.
COPY graphsage/ ./graphsage/
COPY dataset/ ./dataset/
COPY analyze_temporal_graphs.py bert_encoding_temporal.py prepare_graphsage_data.py prepare_synthetic_features.py verify_embeddings.py verify_graphsage_conversion.py ./
COPY README.md LICENSE.txt ./

RUN mkdir -p embeddings processed reports /hf-cache \
    && python -m graphsage.snapshot_batch --self-test \
    && python -m graphsage.synthetic_transfer --self-test

# Start an interactive shell by default; override with any documented CLI.
CMD ["bash"]
