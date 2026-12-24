#!/usr/bin/env bash
# Train both models on the main split, one after the other, and score each on the
# validation cars. Test scores are asked for by hand, once (see judge.py).
#
# Start:  nohup bash scripts/train_main.sh > $HOME/drivaerml/runs/main.log 2>&1 &
# Stop:   pkill -TERM -f "scripts/train.py"   (saves a checkpoint, ends the queue)
# Resume: the start command again; finished runs are passed over.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")"
source "$here/env.sh"
python="$STUDY_ROOT/venv/bin/python"
for model in transolver meshgraphnet; do
    run_dir="$STUDY_RUNS/${model}_full"
    mkdir -p "$run_dir"
    echo "$(date '+%F %T') $model: training, log $run_dir/train.log"
    "$python" -u "$here/train.py" --run-dir "$run_dir" --model "$model" >> "$run_dir/train.log" 2>&1
    echo "$(date '+%F %T') $model: scoring on the validation cars"
    "$python" "$here/judge.py" net --run-dir "$run_dir" --on val > "$run_dir/judge_val.log" 2>&1
done
echo "$(date '+%F %T') queue finished"
