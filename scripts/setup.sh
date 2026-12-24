#!/usr/bin/env bash
# Build the Python environment inside the study folder. No sudo, no system packages.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")"
source "$here/env.sh"
venv="$STUDY_ROOT/venv"
[ -x "$venv/bin/python" ] || uv venv --python /usr/bin/python3 "$venv"
if [ -f "$here/../requirements.lock" ]; then
    reqs="$here/../requirements.lock"
else
    reqs="$here/../requirements.txt"
fi
uv pip install --python "$venv/bin/python" --index-strategy unsafe-best-match -r "$reqs"
# No prebuilt torch-scatter for this processor and no CUDA compiler here, so this
# builds its CPU kernels only (about 6 minutes). The sum and mean that
# MeshGraphNet uses are plain PyTorch operations and still run on the GPU.
uv pip install --python "$venv/bin/python" --no-build-isolation torch-scatter==2.1.2
echo "setup complete: $venv"
