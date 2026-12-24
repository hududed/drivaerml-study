#!/usr/bin/env bash
# Start train.py so it survives a closed SSH session.
#   start_training.sh RUN_NAME [train.py options]
# Log:    $STUDY_RUNS/RUN_NAME/train.log
# Stop:   kill -TERM "$(cat $STUDY_RUNS/RUN_NAME/pid)"   (saves a checkpoint first)
# Resume: run the same command again.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")"
source "$here/env.sh"
run_dir="$STUDY_RUNS/$1"
shift
mkdir -p "$run_dir"
if [ -f "$run_dir/pid" ] && kill -0 "$(cat "$run_dir/pid")" 2>/dev/null; then
    echo "already running: $(cat "$run_dir/pid")" >&2
    exit 1
fi
nohup "$STUDY_ROOT/venv/bin/python" -u "$here/train.py" --run-dir "$run_dir" "$@" \
    >> "$run_dir/train.log" 2>&1 < /dev/null &
echo $! > "$run_dir/pid"
echo "started $! log $run_dir/train.log"
