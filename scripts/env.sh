# Source this on the Orin. It keeps every cache, temporary file and data file
# inside one folder, so removing that folder removes the whole study.
export STUDY_ROOT="${STUDY_ROOT:-$HOME/drivaerml}"
export STUDY_DATA="$STUDY_ROOT/data"
export STUDY_RUNS="$STUDY_ROOT/runs"
export UV_CACHE_DIR="$STUDY_ROOT/.cache/uv"
export XDG_CACHE_HOME="$STUDY_ROOT/.cache"
export WARP_CACHE_PATH="$STUDY_ROOT/.cache/warp"
export HF_HOME="$STUDY_ROOT/.cache/huggingface"
export TORCH_HOME="$STUDY_ROOT/.cache/torch"
export TMPDIR="$STUDY_ROOT/.tmp"
export UV_HTTP_TIMEOUT=600
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$STUDY_DATA" "$STUDY_RUNS" "$TMPDIR"
