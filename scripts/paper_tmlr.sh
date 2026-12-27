#!/usr/bin/env bash
# Build the TMLR version of the paper, with and without the author's name.
#
#   bash scripts/paper_tmlr.sh
#
# Writes paper_tmlr.pdf (named) in the repository root, and
# paper/build/paper_tmlr_anonymous.pdf, which git ignores and which must stay
# out of the repository. Needs latexmk and pdflatex. The numbers come from
# scripts/summarize.py and the charts from scripts/figures.py --format pdf.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
build=$repo/paper/build
mkdir -p "$build"

# One fixed date in universal time, and no TeX version or file path inside the
# PDFs, so that neither copy says where or when it was made.
export SOURCE_DATE_EPOCH=1798243200 FORCE_SOURCE_DATE=1 TZ=UTC0
clean='\pdfsuppressptexinfo=-1 \pdftrailerid{}'

build_one() {  # name, extra TeX before the paper
    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -silent \
        -outdir="$build" -jobname="$1" \
        -usepretex="$clean $2" "$repo/paper/main.tex"
}

build_one paper_tmlr ''
build_one paper_tmlr_anonymous '\def\anonymouscopy{1}'
cp "$build/paper_tmlr.pdf" "$repo/paper_tmlr.pdf"
