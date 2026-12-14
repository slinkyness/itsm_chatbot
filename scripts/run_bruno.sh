#!/usr/bin/env bash
# scripts/run_bruno.sh
# ─────────────────────────────────────────────────────────────────────────────
# Brings up the docker-compose mocks, starts the gateway, and runs the Bruno
# collection under tests/bruno/itsm-gateway against them.
#
# Requires:
#   - Docker (docker compose)
#   - config.yaml at the repo root (cp config.yaml.example config.yaml — the
#     mock env's defaults match config.yaml.example's localhost ports as-is)
#   - the Bruno CLI on PATH: npm i -g @usebruno/cli (needs Node >= 20 — the
#     package's own crypto.subtle usage throws under Node 18; see
#     tests/bruno/itsm-gateway/README.md's "Bruno CLI" section)
#   - the repo's own Python env active (.venv1, or whatever runs uvicorn here)
#
# Usage:
#   scripts/run_bruno.sh                 # full stack up, full collection, then tears down
#   scripts/run_bruno.sh --keep-up        # leave docker compose + gateway running after
#   scripts/run_bruno.sh <folder>         # run one folder only, e.g. incidents
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

KEEP_UP=0
TARGET="tests/bruno/itsm-gateway"
for arg in "$@"; do
  if [ "$arg" = "--keep-up" ]; then
    KEEP_UP=1
  else
    TARGET="tests/bruno/itsm-gateway/$arg"
  fi
done

if ! command -v bru >/dev/null 2>&1; then
  echo "error: 'bru' CLI not found on PATH. Install it with: npm i -g @usebruno/cli" >&2
  echo "       (requires Node >= 20)" >&2
  exit 1
fi

if [ ! -f config.yaml ]; then
  echo "error: config.yaml not found at repo root. Run: cp config.yaml.example config.yaml" >&2
  exit 1
fi

mkdir -p logs

echo "==> docker compose up -d (mocks)"
docker compose -f docker/docker-compose.yml up -d mongo tickets prediction knowledge squid external-rag

echo "==> waiting for mocks to accept connections"
for port in 8001 8002 8004 8005 8006; do
  for _ in $(seq 1 30); do
    if curl -sf "http://localhost:${port}/docs" >/dev/null 2>&1 || curl -sf "http://localhost:${port}/openapi.json" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
done

echo "==> starting the gateway (uvicorn app.main:app) in the background"
uvicorn app.main:app --port 8000 --log-level warning &
GATEWAY_PID=$!
trap 'kill "$GATEWAY_PID" 2>/dev/null || true; if [ "$KEEP_UP" -eq 0 ]; then docker compose -f docker/docker-compose.yml down; fi' EXIT

for _ in $(seq 1 30); do
  if curl -sf "http://localhost:8000/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "==> bru run $TARGET --env mock"
bru run "$TARGET" --env mock --reporter-junit logs/bruno_junit.xml

echo "==> done — junit report at logs/bruno_junit.xml"
