#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."

#stop everything started by dev-up (api, web, every worker)
for pidfile in .dev/*.pid; do
    [ -e "$pidfile" ] || continue
    echo "Stopping $(basename "$pidfile" .pid)..."
    kill "$(cat "$pidfile")" 2>/dev/null || true
    rm -f "$pidfile"
done

#leftovers: workers by name, servers by the port they listen on (not clients like the browser)
pkill -f "app.workers." 2>/dev/null || true
lsof -ti tcp:8000 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true
lsof -ti tcp:3000 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true
echo "Servers and workers stopped."

#stop the docker containers
echo "Stopping the docker containers..."
docker compose down

#close docker desktop
echo "Closing Docker Desktop..."
docker desktop stop