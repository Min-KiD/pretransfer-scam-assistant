# The app box's image (EXPERIMENTS.md, D2): the app, the demo seed (app/seed.py) with its data (app/demo_reports.json
# and the demo world app/demo_world.json, both copied with app/) and the watcher (deploy/watcher.py), one image.
# Built by docker compose (docker-compose.yml); see deploy/README.md. Only what .dockerignore lets in is copied: no
# .env, data, caches, test images or weights, no offline world builder (app/build_world.py), and of e7/ only the
# runtime modules (service.py, one_step.py, graph_engine.py, multigraph.py, scorer.py, worker.py), __init__.py, and
# the trained GBDT artifact (e7/artifacts/graph_gbdt.joblib). The packages are
# requirements.lock as it is, so the test runner (pytest) is installed too.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_DB=/data/app.sqlite USAGE_LOG=/data/usage.jsonl DATA_DIR=/data
RUN apt-get update && apt-get install -y --no-install-recommends tzdata && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/app
COPY requirements.lock .
RUN pip install -r requirements.lock
COPY app app
COPY core core
COPY e7 e7
COPY scenarios scenarios
COPY web web
# web/ includes fonts/ (MoMo Trust, OFL, served unmodified with OFL.txt) and samples/ ("Gợi ý dùng thử";
# EXPERIMENTS.md, U4)
COPY deploy/watcher.py deploy/watcher.py

# Non-root; /data (SQLite, usage log, backups) is the compose file's named volume, created owned by this user.
RUN useradd --system --uid 10001 --no-create-home --home-dir /srv/app app && mkdir -p /data && chown app /data
USER app
EXPOSE 8000
# One process: SQLite and in-process state need a single worker; model calls already run in the thread pool. The
# client IP for the per-visitor session limit comes from the proxy's X-Forwarded-For (only the proxy reaches port 8000).
CMD ["sh", "-c", "python -m app.seed && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --proxy-headers --forwarded-allow-ips '*'"]
