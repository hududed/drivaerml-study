#!/usr/bin/env bash
# Copy the code from this checkout to the study folder on the Orin.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
remote="${REMOTE:?set REMOTE to user@host}"
ssh "$remote" mkdir -p $HOME/drivaerml/code
rsync -a --delete --exclude .git --exclude .claude --exclude __pycache__ --exclude data --exclude runs \
    "$repo/" "$remote:$HOME/drivaerml/code/"
