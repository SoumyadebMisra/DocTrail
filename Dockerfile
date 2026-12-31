FROM node:22-bookworm-slim AS web
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /workspace
ENV PYTHONUNBUFFERED=1 HF_HOME=/workspace/model-cache \
    ASK_DOCS_EMBEDDING_BACKEND=onnx-int8 ASK_DOCS_TEMP_DISK_INDEX=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt \
    && useradd --create-home appuser \
    && install -d -o appuser -g appuser /workspace/model-cache
COPY askmydocs/ askmydocs/
COPY --from=web /build/dist/ web/dist/
USER appuser
RUN python -m askmydocs.embedding
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.getenv('PORT', '8000') + '/api/health', timeout=3)"]
CMD ["sh", "-c", "exec python -m uvicorn askmydocs.service.api:app --host 0.0.0.0 --workers 1 --port \"${PORT:-8000}\""]
