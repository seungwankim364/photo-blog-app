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

#run the crop_worker sqs
echo "Starting the crop SQS worker queue..."
nohup python -m app.workers.crop_worker < /dev/null > ../../.dev/crop_worker.log 2>&1 &
echo $! > ../../.dev/crop_worker.pid


#run the frontend server in the background
echo "Starting the frontend server..."
cd ../web
nohup npm run dev > ../../.dev/web.log 2>&1 &
echo $! > ../../.dev/web.pid

#oepn the frontend in the default browser
echo "Opening the frontend in the default browser..."
open http://localhost:3000



