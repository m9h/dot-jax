#!/usr/bin/env bash
# Rebuild the manuscript from the committed result files.
#   tangle: generate.py turns results/*.json into generated_*.tex and figures/
#   weave:  tectonic compiles paper.tex, which \input's the generated files
# Needs NumPy, Matplotlib and tectonic. No JAX, no GPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TECTONIC="${TECTONIC:-tectonic}"
PYTHON="${PYTHON:-$HERE/../.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON=python3
"$PYTHON" "$HERE/generate.py"                                  # tangle
"$PYTHON" "$HERE/check_macros.py"                              # every number in the text is generated
( cd "$HERE" && "$TECTONIC" --keep-logs --reruns 3 paper.tex ) # weave
echo "built paper/paper.pdf"
