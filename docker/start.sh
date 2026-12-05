#!/usr/bin/env bash
# Starts the Self-RAG app inside the container (Phase 9, D-080): the API on the container's own
# 127.0.0.1:8765, then the UI on 0.0.0.0:8501 (compose.yaml publishes it to this computer only).
# Like scripts/run_app.sh on a Mac, but without lsof, open or uv, and the key is never read
# from the environment: it is entered in the UI key panel and kept in memory only (D-066).
# If either program stops, the other is stopped and the container exits, so Docker shows it.
set -euo pipefail

cd /app
DATA="${SELFRAG_STORAGE_DIR:-/data}"
API_URL="http://127.0.0.1:8765"

unset GOOGLE_API_KEY GEMINI_API_KEY

API_PID=""
UI_PID=""
stop_all() {
  for pid in "$API_PID" "$UI_PID"; do
    if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi
  done
  wait 2>/dev/null || true
}
# Installed before anything starts, so a stop signal at any moment ends what is running.
trap 'stop_all; exit 143' TERM INT

# First start: an empty app folder (there is no storage/ to copy from in the image).
if [ ! -f "$DATA/app.sqlite" ]; then
  python scripts/seed_app_storage.py --dest "$DATA" --or-empty
fi

# The volume keeps the last run's token; the UI must wait for the API to write a fresh one.
rm -f "$DATA/.token"

uvicorn --factory app.api.main:create_from_env --host 127.0.0.1 --port 8765 &
API_PID=$!

api_ready() {
  python -c '
import sys
from pathlib import Path

import httpx

token = (Path(sys.argv[1]) / ".token").read_text().strip()
reply = httpx.get(sys.argv[2] + "/health", headers={"X-SelfRAG-Token": token}, timeout=3)
sys.exit(0 if reply.status_code == 200 else 1)
' "$DATA" "$API_URL" 2>/dev/null
}

echo "Starting the API..."
WAIT="${API_WAIT_SECONDS:-90}"
DEADLINE=$((SECONDS + WAIT))
READY=0
while [ "$SECONDS" -lt "$DEADLINE" ]; do
  if ! kill -0 "$API_PID" 2>/dev/null; then  # the API exited: report why, with its own code
    set +e
    wait "$API_PID"
    STATUS=$?
    set -e
    echo "The API stopped before it was ready (status $STATUS); see its output above." >&2
    [ "$STATUS" -eq 0 ] && STATUS=1
    exit "$STATUS"
  fi
  if [ -f "$DATA/.token" ] && api_ready; then READY=1; break; fi
  sleep 1
done
if [ "$READY" != 1 ]; then
  echo "The API did not start in time ($WAIT s)." >&2
  stop_all
  exit 1
fi
echo "API ready."

# --browser.serverAddress: without it Streamlit asks checkip.amazonaws.com for this computer's
# public IP on every start (a third-party request) and prints it in the log.
SELFRAG_API_URL="$API_URL" streamlit run app/ui/streamlit_app.py \
  --server.address 0.0.0.0 --server.port 8501 --browser.serverAddress localhost &
UI_PID=$!

echo "UI at http://localhost:8501 (once the container's port is published)."
set +e
wait -n "$API_PID" "$UI_PID"
STATUS=$?
set -e
echo "A program stopped (status $STATUS); stopping the container." >&2
stop_all
[ "$STATUS" -eq 0 ] && STATUS=1
exit "$STATUS"
