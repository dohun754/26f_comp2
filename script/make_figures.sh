#!/bin/bash
# Local only: data/step4, data/step4plus, data/step5, data/step9, data/step10,
# data/step13 + step-1 benchmarks ->
# docs/figures/*.pdf, *.png and the Markdown tables in docs/figures/data.
# LaTeX aux/log files stay in _work/figures_build.
set -e
cd "$(dirname "$0")/.."
python3 -I script/prepare_plots.py data/step4 docs/figures/data \
    data/step1_titanrtx titan data/step1_v100 v100
python3 -I script/analyze_study.py data/step4plus data/step1_titanrtx docs/figures/data \
    > docs/figures/data/study_tables.md
# Host DGEMM and host-device copies from the five-run repeats of Step 13.
python3 -I script/analyze_final.py data/step5 data/step5/v100 docs/figures/data data/step13 \
    > docs/figures/data/final_tables.md
python3 -I script/analyze_extcmp.py data/step9 docs/figures/data \
    > docs/figures/data/step9_tables.md
python3 -I script/analyze_step10.py data/step10 docs/figures/data \
    > docs/figures/data/step10_tables.md
python3 -I script/analyze_step10_c1.py data/step10 data/step10/c1 data/step5 docs/figures/data \
    > docs/figures/data/step10_c1_tables.md
# Step 13: every timing of the report in five runs; the medians of the study
# runs feed the time model and the fits again.
python3 -I script/analyze_step13.py data docs/figures/data/step13 \
    > docs/figures/data/step13_tables.md
python3 -I script/analyze_study.py docs/figures/data/step13/median docs/figures/data/step13/median \
    docs/figures/data/step13 unpadded > docs/figures/data/step13_study_tables.md
cd docs/figures
B=../../_work/figures_build
mkdir -p $B
for f in ../../script/figures/fig_*.tex; do
  b=$(basename "$f" .tex)
  # Two passes: legends placed with \ref need the .aux of the first one.
  if PATH=/usr/bin:/bin pdflatex -interaction=nonstopmode -output-directory=$B \
       -jobname="$b" "$f" > /dev/null 2>&1 &&
     PATH=/usr/bin:/bin pdflatex -interaction=nonstopmode -output-directory=$B \
       -jobname="$b" "$f" > /dev/null 2>&1; then
    cp "$B/$b.pdf" .
    pdftoppm -png -r 200 -singlefile "$b.pdf" "$b"
    echo "built $b"
  else
    echo "pdflatex failed: $b"; grep "^!" "$B/$b.log" | head -3
  fi
done
