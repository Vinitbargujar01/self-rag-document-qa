#!/usr/bin/env bash
# Start the Self-RAG app (Phase 6, D-066): the API on 127.0.0.1:8765 and the UI on
# 127.0.0.1:8501, both on this machine only. Ctrl-C stops both.
#
#   scripts/run_app.sh                # no key at start: add yours in the UI's key panel
#   scripts/run_app.sh --env-key      # the .env key is the fallback (uv run --env-file .env)
#   scripts/run_app.sh --api-only     # the API alone (curl checks)
#
# Starting sends no Gemini request. The app data lives in appdata/ (seeded once from storage/,
# 0 requests). Only the API process can see a key; the UI runs with the key variables unset.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
APP_DIR="$ROOT/appdata"
API_URL="http://127.0.0.1:8765"
UI_URL="http://127.0.0.1:8501"
ENV_KEY=0
API_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --env-key) ENV_KEY=1 ;;
    --api-only) API_ONLY=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN > /dev/null 2>&1; }
for port in 8765 $([ "$API_ONLY" = 0 ] && echo 8501); do
  if busy "$port"; then
    echo "Port $port is already in use: is the app already running? Stop it first (Ctrl-C in its window)." >&2
    exit 1
  fi
done

if [ ! -f "$APP_DIR/app.sqlite" ]; then
  echo "First run: preparing appdata/ (seeded from storage/ if it exists; 0 requests)..."
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \
    uv run python scripts/seed_app_storage.py --dest "$APP_DIR" --or-empty
fi

rm -f "$APP_DIR/.token"  # the server writes a fresh one; the UI waits for it
API_CMD=(uv run)
if [ "$ENV_KEY" = 1 ]; then
  [ -f .env ] || { echo ".env not found; start without --env-key and add a key in the UI" >&2; exit 2; }
  API_CMD+=(--env-file .env)
fi
API_CMD+=(uvicorn --factory app.api.main:create_from_env --host 127.0.0.1 --port 8765)

PIDS=()
stop() {
  trap - INT TERM EXIT  # run once: Ctrl-C would otherwise trigger INT and then EXIT
  echo; echo "Stopping the app..."
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap stop INT TERM EXIT

if [ "$ENV_KEY" = 1 ]; then
  SELFRAG_STORAGE_DIR="$APP_DIR" HF_HUB_OFFLINE=1 "${API_CMD[@]}" > >(tee "$APP_DIR/server.log") 2>&1 &
else
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY SELFRAG_STORAGE_DIR="$APP_DIR" HF_HUB_OFFLINE=1 \
    "${API_CMD[@]}" > >(tee "$APP_DIR/server.log") 2>&1 &
fi
PIDS+=($!)

echo "Starting the API..."
API_UP=0
for _ in $(seq 1 60); do
  kill -0 "${PIDS[0]}" 2>/dev/null || break  # the API exited (see appdata/server.log)
  if [ -f "$APP_DIR/.token" ] && \
     curl -sf -o /dev/null -H "X-SelfRAG-Token: $(cat "$APP_DIR/.token")" "$API_URL/health"; then
    API_UP=1; break
  fi
  sleep 1
done
[ "$API_UP" = 1 ] || { echo "The API did not start; see appdata/server.log" >&2; exit 1; }
echo "API ready at $API_URL (token in appdata/.token)"

if [ "$API_ONLY" = 0 ]; then
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY SELFRAG_STORAGE_DIR="$APP_DIR" SELFRAG_API_URL="$API_URL" \
    uv run streamlit run app/ui/streamlit_app.py --server.port 8501 > "$APP_DIR/ui.log" 2>&1 &
  PIDS+=($!)
  UI_UP=0
  for _ in $(seq 1 60); do
    kill -0 "${PIDS[1]}" 2>/dev/null || break  # the UI exited (see appdata/ui.log)
    curl -sf -o /dev/null "$UI_URL/_stcore/health" && { UI_UP=1; break; }
    sleep 1
  done
  [ "$UI_UP" = 1 ] || { echo "The UI did not start; see appdata/ui.log" >&2; exit 1; }
  echo "UI ready at $UI_URL"
  [ "${SELFRAG_NO_BROWSER:-0}" = 1 ] || { command -v open > /dev/null && open "$UI_URL"; } || true
fi
echo "Press Ctrl-C to stop."
wait
