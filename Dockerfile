# syntax=docker/dockerfile:1.7
# API image: FastAPI + LangGraph agent + CLI (`filing-agent` subcommands).
#
#   docker build -t filing-agent-api .
#   docker run filing-agent-api                # serve on :8000
#   docker run filing-agent-api init           # create tables + indexes (k8s Job)

ARG PYTHON_VERSION=3.12

# ---- builder: resolve and install dependencies into a venv ----------------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH
RUN python -m venv /opt/venv

# CPU-only torch first: sentence-transformers would otherwise pull the CUDA
# build, which adds several GB for a GPU this image never has.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

# Dependencies only, read from pyproject.toml — so this layer is rebuilt when
# dependencies change, not on every source edit.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# OpenBB generates its extension interface into site-packages on first import.
# Do it now: at runtime the venv is read-only to the non-root user, and
# ingestion fails with "Permission denied: .../openbb/.build.lock".
RUN python -c "import openbb; openbb.build()"

# Bake the embedding model into the image so pods start without a download
# and work with no egress to Hugging Face.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# ---- runtime ---------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1

RUN useradd --create-home --uid 10001 app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf

WORKDIR /app
# Source runs from /app (on PYTHONPATH) rather than being pip-installed, so the
# eval datasets and recorded runs under agent/eval/ ship with it.
COPY --chown=app:app agent ./agent

# Numeric UID so Kubernetes runAsNonRoot can verify it (it cannot resolve names).
USER 10001
EXPOSE 8000
ENTRYPOINT ["python", "-m", "agent.cli"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
