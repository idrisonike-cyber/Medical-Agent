# syntax=docker/dockerfile:1
# Single-image deploy for the Medical Insights Agents web app.
# Stage 1 builds the React/Vite frontend; stage 2 runs the FastAPI backend, which
# serves that built UI at "/" (see src/mia/webapi/server.py). Everything is mock-mode,
# so the image needs no external providers or secrets.

# ---------- Stage 1: build the React/Vite frontend ----------
FROM node:20-slim AS webbuild
WORKDIR /app/webui
COPY webui/package.json webui/package-lock.json ./
RUN npm ci
COPY webui/ ./
RUN npm run build          # emits /app/webui/dist

# ---------- Stage 2: Python runtime ----------
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

# Editable install keeps the package source at /app/src, so the server's
# __file__-relative paths resolve to /app (where config.yaml, evals/, webui/dist live).
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install -e . "uvicorn[standard]>=0.30"

# Runtime assets the server reads by repo-relative path
COPY config.yaml ./
COPY evals/ ./evals/
COPY --from=webbuild /app/webui/dist ./webui/dist

EXPOSE 8000
# Render (and most PaaS) inject $PORT; default to 8000 for local `docker run`.
CMD ["sh", "-c", "uvicorn mia.webapi.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
