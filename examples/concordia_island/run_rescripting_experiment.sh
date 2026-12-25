#!/usr/bin/env bash
# Two-arm nightly-rescripting experiment: identical runs except the treatment.
# Usage (from the repository root):
#   bash examples/concordia_island/run_rescripting_experiment.sh
# Stop one arm cleanly (final survey and outputs are still written):
#   touch local_runs/<arm>/STOP
# To end both at the same simulated time: STOP_AT=2026-01-13T07:00
set -euo pipefail
cd "$(dirname "$0")/../.."

NAME="${NAME:-Sarah Graham}"
export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
COMMON=(
  --personas_date=concordia_island_100 --agents="${AGENTS:-5}" --ticks="${TICKS:-240}"
  --start_time="Thursday, January 1st, 7:00 AM"
  --agent_prefab=esa --engine_type=async
  --api_type=ollama --model_name="${MODEL:-qwen3:8b}" --think=off --poll=True
  --context_window=16384 --embedder_type=sentence_transformers
  --stream_logs=True --stop_at="${STOP_AT:-}"
  --verbosity=-1  # Warnings and errors only; keeps run.log small.
  --scripted_openers="$NAME"  # Same openers in both arms.
  --first_dates=False  # Date events would add unscripted situations.
  --laid_off_agents="$NAME" --tracked_agents="$NAME"
)

for ARM in ${ARMS:-control treatment}; do
  OUT=local_runs/$ARM
  if [[ -e $OUT ]]; then
    echo "$OUT already exists; move it away first." >&2
    exit 1
  fi
  mkdir -p "$OUT"
  git rev-parse HEAD > "$OUT/code_version.txt"
  EXTRA=()
  if [[ $ARM == treatment ]]; then
    EXTRA=(--nightly_rescripting=True --rescripting_agents="$NAME")
  fi
  nohup python -m examples.concordia_island.run \
    "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --output_dir="$OUT" \
    > "$OUT/run.log" 2>&1 &
  echo "$ARM pid=$! out=$OUT"
done
