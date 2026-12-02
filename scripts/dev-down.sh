#!/bin/bash

set -uo pipefail
cd "$(dirname "$0")/.."

#stop the backend server
if [ -f .dev/api.pid ]; then
    echo "Stopping the backend server..."
    kill "$(cat .dev/api.pid)" 2>/dev/null || true
    rm .dev/api.pid
fi
lsof -ti ":8000" | xargs kill -9 2>/dev/null || true

echo "Backend server stopped."

#stop the frontend server
if [ -f .dev/web.pid ]; then
    echo "Stopping the frontend server..."
    kill "$(cat .dev/web.pid)" 2>/dev/null || true
    rm .dev/web.pid
fi
lsof -ti ":3000" | xargs kill -9 2>/dev/null || true

echo "Frontend server stopped."

#stop the docker containers
echo "Stopping the docker containers..."
docker compose down

#close docker desktop
echo "Closing Docker Desktop..."
docker desktop stop
