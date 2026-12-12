# Tyńda server with the built admin panel. Build from the repository root:
#   docker build -f deploy/server.Dockerfile -t auscult-server .
FROM node:22-alpine AS admin
WORKDIR /admin
COPY admin/package.json admin/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY admin/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# CPU build of torch: the server needs no GPU (the students answer in seconds on a CPU)
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5"
COPY ml/pyproject.toml ml/
COPY ml/cardio ml/cardio
COPY server/pyproject.toml server/
COPY server/heartapi server/heartapi
RUN pip install ./ml ./server "psycopg[binary]>=3.2"
COPY --from=admin /admin/dist /app/admin
RUN useradd --system --uid 10001 auscult && mkdir -p /data && chown auscult /data
USER auscult
ENV MODELS_DIR=/models DATA_DIR=/data ADMIN_DIST=/app/admin
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "heartapi.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
