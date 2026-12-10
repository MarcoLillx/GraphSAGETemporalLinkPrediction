# CPU runtime for the adapted PyTorch project (Linux, amd64).
ARG PYTHON_IMAGE=python:3.14-slim-bookworm
FROM ${PYTHON_IMAGE}
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PIP_NO_CACHE_DIR=1 HF_HOME=/cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.docker.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements.docker.txt \
    && python -m pip check \
    && python -m pip freeze > /opt/container-requirements.lock.txt
COPY graphsage/ ./graphsage/
COPY bert_encoding_temporal.py verify_embeddings.py analyze_temporal_graphs.py prepare_graphsage_data.py verify_graphsage_conversion.py audit_synthetic_snapshots.py ./
RUN python -m graphsage.models --self-test \
    && python -m graphsage.metrics --self-test \
    && python -m graphsage.supervised_train --self-test
CMD ["bash"]
