#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT_DIR/.run_libero_vnc.pid"
HUD_STATE_DIR="$ROOT_DIR/.hud_state"

if [[ ! -f "$PID_FILE" ]]; then
    echo "No PID file found: $PID_FILE"
    exit 0
fi

PID="$(cat "$PID_FILE")"

if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    for _ in $(seq 1 20); do
        if ! kill -0 "$PID" 2>/dev/null; then
            break
        fi
        sleep 0.2
    done
    if kill -0 "$PID" 2>/dev/null; then
        kill -TERM "$PID" 2>/dev/null || true
    fi
    echo "Stopped PID $PID"
else
    echo "Process $PID was not running"
fi

rm -f "$PID_FILE"
touch "$HUD_STATE_DIR/STOP"
