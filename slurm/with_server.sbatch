#!/bin/bash
#SBATCH --job-name=baselinedb
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --dependency=singleton
#SBATCH --output=baselinedb_%j.out

# Start the model server, wait for it, run a command against it, then stop the server.
# --base-url is added to the command. Submit from the root of this repository:
#
#   export MODEL_PATH=/path/to/Qwen3.8-Flash-Next-FP8
#   sbatch slurm/with_server.sbatch python scripts/05_extract.py --db data/baselines.db
#   sbatch slurm/with_server.sbatch python scripts/07_verify.py run --out data/verify --stop-after 9000
#
# Fifteen minutes before the time limit the command gets SIGTERM; both steps resume in the next job. `singleton` runs
# one job at a time, because only one process may write a database.
set -e
: "${MODEL_PATH:?set MODEL_PATH}"
PORT=$(python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")

bash scripts/serve_model.sh "${MODEL_PATH}" "${PORT}" &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null; wait ${SERVER} 2>/dev/null || true' EXIT
until curl -sf "http://localhost:${PORT}/health" > /dev/null; do
    kill -0 ${SERVER} 2>/dev/null || { echo "the server stopped before it was ready"; exit 1; }
    sleep 5
done

"$@" --base-url "http://localhost:${PORT}/v1" &
COMMAND=$!
trap 'kill -TERM ${COMMAND} 2>/dev/null' USR1
wait ${COMMAND} || { wait ${COMMAND}; }     # the first wait also returns when the signal arrives
