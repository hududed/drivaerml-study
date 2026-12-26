#!/usr/bin/env bash
# Train both models on the main split four more times (seeds 1 to 4), and score
# each finished run once on the validation cars and once on the test cars. The
# rule for these runs is in PASS_MARKS.md. About 26 hours on the Orin.
#
# Start:  nohup bash scripts/train_repeats.sh > $HOME/drivaerml/runs/repeats.log 2>&1 &
# Stop:   pkill -TERM -f "scripts/train.py"   (saves a checkpoint, ends the queue)
# Resume: the start command again; finished runs and scores are passed over.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")"
source "$here/env.sh"
python="$STUDY_ROOT/venv/bin/python"
for seed in 1 2 3 4; do
    for model in transolver meshgraphnet; do
        run_dir="$STUDY_RUNS/${model}_full_seed${seed}"
        mkdir -p "$run_dir"
        echo "$(date '+%F %T') $model seed $seed: training, log $run_dir/train.log"
        "$python" -u "$here/train.py" --run-dir "$run_dir" --model "$model" --seed "$seed" \
            >> "$run_dir/train.log" 2>&1
        for on in val test; do
            score="$STUDY_RUNS/judge/full_${on}_${model}-seed${seed}.json"
            if [ -f "$score" ]; then continue; fi
            echo "$(date '+%F %T') $model seed $seed: scoring on the $on cars"
            "$python" "$here/judge.py" net --run-dir "$run_dir" --on "$on" \
                > "$run_dir/judge_$on.log" 2>&1
        done
    done
done
echo "$(date '+%F %T') queue finished"
