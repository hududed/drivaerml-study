#!/usr/bin/env bash
# Train both models on the out-of-range geometry split, one after the other.
# The neural models train on 305 of the 339 geometry_train cars and hold out 34
# for progress reports; the judge scores them once on the 97 geometry_test cars.
#
# Start:  nohup bash scripts/train_geometry.sh > $HOME/drivaerml/runs/geometry.log 2>&1 &
# Stop:   pkill -TERM -f "scripts/train.py"   (saves a checkpoint, ends the queue)
# Resume: the start command again; finished runs are passed over.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")"
source "$here/env.sh"
python="$STUDY_ROOT/venv/bin/python"
for model in transolver meshgraphnet; do
    run_dir="$STUDY_RUNS/${model}_geometry"
    mkdir -p "$run_dir"
    echo "$(date '+%F %T') $model: training, log $run_dir/train.log"
    "$python" -u "$here/train.py" --run-dir "$run_dir" --model "$model" --split geometry \
        >> "$run_dir/train.log" 2>&1
    echo "$(date '+%F %T') $model: finished training"
done
echo "$(date '+%F %T') queue finished"
