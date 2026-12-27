#!/usr/bin/env bash
# Build the Computers & Fluids version of the paper, and the same text for arXiv.
#
#   bash scripts/paper_cf.sh
#
# Writes paper/build/paper_cf.pdf (line numbers, for the journal) and
# paper/build/paper_cf_arxiv.pdf (without them). Git ignores both. Needs latexmk
# and pdflatex. The numbers come from scripts/summarize.py and scripts/effects.py,
# the charts from scripts/figures.py --format pdf and scripts/figures_cf.py. What
# only the author can settle is in paper/cf/to_confirm.tex.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
build=$repo/paper/build
mkdir -p "$build"

# One fixed date, and no TeX version or file path inside the PDFs.
export SOURCE_DATE_EPOCH=1798329600 FORCE_SOURCE_DATE=1 TZ=UTC0
clean='\pdfsuppressptexinfo=-1 \pdftrailerid{}'

# Numbered references in Elsevier's style show the DOI or arXiv number by themselves,
# so a web address or a second arXiv number beside it is left out.
python3 -I - "$repo/paper/references.bib" "$build/references_cf.bib" <<'PY'
import re
import sys

entries = re.split(r"(?m)^(?=@)", open(sys.argv[1], encoding="utf-8").read())
for i, entry in enumerate(entries):
    if re.search(r"(?m)^\s*(doi|eprint)\s*=", entry):
        entry = re.sub(r"(?m)^\s*url\s*=.*\n", "", entry)
    if re.search(r"(?m)^\s*eprint\s*=", entry):
        entry = re.sub(r"(?m)^\s*howpublished\s*=.*\n", "", entry)
    entries[i] = entry
open(sys.argv[2], "w", encoding="utf-8").write("".join(entries))
PY
export BIBINPUTS="$build:"

build_one() {  # name, extra TeX before the paper
    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -silent \
        -outdir="$build" -jobname="$1" \
        -usepretex="$clean $2" "$repo/paper/cf/main.tex"
}

build_one paper_cf ''
build_one paper_cf_arxiv '\def\arxivcopy{1}'
