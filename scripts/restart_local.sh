#!/usr/bin/env bash
# Restart hook for scripts/split_demo.sh when running the service locally
# (no docker daemon). Kills the uvicorn process recorded in the pidfile (plus
# any stale one started with this exact module path) and starts a fresh one
# with the same environment.
#
# IMPORTANT: matching is restricted to "python* -m uvicorn app.main:app" so
# the demo script itself (whose command line merely contains the word
# uvicorn inside an environment variable) is never signalled.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="${LOG:-/tmp/bn_service.log}"
PIDFILE="${PIDFILE:-/tmp/bn_service.pid}"

if [[ -f "$PIDFILE" ]]; then
  kill "$(cat "$PIDFILE")" 2>/dev/null || true
fi
# Match only real uvicorn processes (comm is the interpreter), never the
# parent shell whose command line merely contains this pattern as text.
for pid in $(pgrep -f "uvicorn app\.main:app" 2>/dev/null || true); do
  if [[ "$(ps -o comm= -p "$pid" 2>/dev/null)" == python* ]]; then
    kill "$pid" 2>/dev/null || true
  fi
done
sleep 1

cd "$ROOT"
MAX_ACTIVATION_ROWS="${MAX_ACTIVATION_ROWS:-64}" \
TEMP_DIR="${TEMP_DIR:-/tmp/bn_calib_tmp}" \
STATE_DIR="${STATE_DIR:-/tmp/bn_split_state}" \
CREDENTIAL_TTL_SECONDS="${CREDENTIAL_TTL_SECONDS:-30}" \
nohup python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 \
  >"$LOG" 2>&1 &
echo $! > "$PIDFILE"

for _ in $(seq 1 30); do
  curl -sS http://127.0.0.1:8000/health >/dev/null 2>&1 && exit 0
  sleep 1
done
echo "service did not come back up; see $LOG" >&2
exit 1
