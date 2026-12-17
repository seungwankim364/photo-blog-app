#! /bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
#open the docker hub desktop app
echo "Opening Docker Desktop..."
open -a Docker
until docker info >/dev/null 2>&1; do sleep 2; done

#wait for docker to start and be ready
echo "Waiting for Docker to start..."
docker compose up -d --wait

#wait for the Localstack init script to finish
echo "Waiting for Localstack to initialize..."
until curl -s http://localhost:4566/_localstack/init/ready | grep '"completed": true'; do sleep 2; done

#activate the virtual environment
echo "Activating virtual environment..."
cd apps/api
source .venv/bin/activate

#run pip install
echo "Installing dependencies..."
pip install -q -e '.[dev,ml]'

#migrate the database
echo "Migrating the database..."
alembic upgrade head

#run pytest, can ignore the warnings
echo "Running tests..."
pytest --disable-warnings

#run the backend server in the background
echo "Starting the backend server..."
mkdir -p ../../.dev
export STORAGE_BACKEND=s3
export S3_ENDPOINT_URL=http://localhost:4566
export SQS_ENDPOINT_URL=http://localhost:4566
export AWS_ACCESS_KEY_ID=test
export AWS_SECRET_ACCESS_KEY=test
export BEDROCK_PROFILE=photoblog-bedrock
export BEDROCK_MODEL_ID=global.anthropic.claude-sonnet-4-6
export BEDROCK_FAST_MODEL_ID=global.anthropic.claude-haiku-4-5-20251001-v1:0
nohup uvicorn app.main:app --reload --port 8000 > ../../.dev/api.log 2>&1 &
echo $! > ../../.dev/api.pid

#run the worker sqs
echo "Starting the SQS worker queue..."

nohup python -m app.workers.upload_worker < /dev/null > ../../.dev/worker.log 2>&1 &
echo $! > ../../.dev/worker.pid

#run the analyze_worker sqs
echo "Starting the analyze SQS worker queue..."
nohup python -m app.workers.analyze_worker < /dev/null > ../../.dev/analyze_worker.log 2>&1 &
echo $! > ../../.dev/analyze_worker.pid

#run the straighten_worker sqs
echo "Starting the straighten SQS worker queue..."
nohup python -m app.workers.straighten_worker < /dev/null > ../../.dev/straighten_worker.log 2>&1 &
echo $! > ../../.dev/straighten_worker.pid

#run the compose_worker sqs
echo "Starting the compose SQS worker queue..."
nohup python -m app.workers.compose_worker < /dev/null > ../../.dev/compose_worker.log 2>&1 &
echo $! > ../../.dev/compose_worker.pid


#run the frontend server in the background
echo "Starting the frontend server..."
cd ../web
nohup npm run dev > ../../.dev/web.log 2>&1 &
echo $! > ../../.dev/web.pid

#oepn the frontend in the default browser
echo "Opening the frontend in the default browser..."
open http://localhost:3000



