# EduOS, as it runs on a server (Milestone 9).
#
# Built by GitHub on every push (.github/workflows/ci.yml), which also starts
# it and checks it answers. A host builds the same file from the repository.
#
# What it needs at run time, all as environment variables (see
# .env.production.example): DATABASE_URL, ANTHROPIC_API_KEY,
# ENVIRONMENT=production, and a disk mounted at /data for uploads and
# figures. PORT is set by most hosts; 8000 otherwise.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    UPLOAD_DIR=/data/uploads \
    PORT=8000

WORKDIR /app

# Libraries first, so changing EduOS's code does not reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The search and ranking models, downloaded once here rather than on the
# first student's question after every restart. Must match EMBEDDING_MODEL
# and the reranker in ai/retrieval/rerank.py.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RUN python -c "from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding(model_name='${EMBEDDING_MODEL}'); \
TextCrossEncoder(model_name='${RERANK_MODEL}'); \
print('models ready')"

COPY apps ./apps
COPY ai ./ai
COPY web ./web
COPY scripts ./scripts
COPY content ./content

# Not root: a mistake in EduOS cannot then change the system it runs on.
RUN useradd --create-home --uid 10001 eduos \
    && mkdir -p /data/uploads /data/figures \
    && chown -R eduos:eduos /data /models
USER 10001

EXPOSE 8000

# The host also checks this; 503 means the database cannot be reached.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=8)" || exit 1

# One worker: the models take most of the memory, and a second copy of them
# would need a bigger (dearer) server. --proxy-headers: the host's HTTPS
# front tells EduOS the address was https, so links and cookies say so too.
CMD ["sh", "-c", "exec uvicorn apps.api.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*' --no-access-log"]
