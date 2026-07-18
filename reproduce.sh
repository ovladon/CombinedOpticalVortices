#!/usr/bin/env bash
# Reproduce every number and figure in the manuscript from scratch.
# Takes ~45 min on a 16-core machine (most of it exp3's Monte Carlo).
set -euo pipefail
cd "$(dirname "$0")"

python3 -m pytest tests/ -q
python3 -m covort.experiments.exp1_design_sweep
python3 -m covort.experiments.exp2_propagation
python3 -m covort.experiments.exp3_turbulence_montecarlo
python3 -m covort.experiments.exp4_interception
python3 -m covort.experiments.make_figures
python3 -m covort.experiments.export_numbers
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex)
echo "Done: paper/main.pdf"
