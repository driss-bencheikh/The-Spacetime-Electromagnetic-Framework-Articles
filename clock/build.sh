#!/bin/sh
# Assembles clock.tex from parts/ and compiles clock.pdf (three passes). Usage: sh build.sh
set -e
cd "$(dirname "$0")"
cat parts/00_preamble.tex parts/01_intro.tex parts/02_setting.tex parts/03_matter.tex parts/04_charge.tex parts/05_light.tex parts/06_order.tex parts/07_outside.tex \
    parts/08_gravity.tex parts/09_chain.tex parts/10_literature.tex parts/10b_statements.tex > clock.tex
printf '\n\\appendix\n' >> clock.tex
cat parts/11_weights.tex parts/12_checks.tex parts/13_bibliography.tex >> clock.tex
B=$(mktemp -d)
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$B" clock.tex > "$B/log.txt" 2>&1 || { tail -40 "$B/log.txt"; exit 1; }; done
cp "$B/clock.pdf" clock.pdf
grep -E "undefined|multiply defined|Overfull|Missing character" "$B/clock.log" || true
rm -r "$B"
