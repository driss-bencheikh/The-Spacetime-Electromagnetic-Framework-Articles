#!/bin/sh
# Builds turning_octants.pdf; stops on a TeX error and prints open references, wide lines.
cd "$(dirname "$0")" || exit 1
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error turning_octants.tex >/dev/null || { grep -A4 '^!' turning_octants.log; exit 1; }; done
grep -E 'undefined|multiply|Overfull|Rerun to' turning_octants.log; rm -f turning_octants.aux turning_octants.out turning_octants.log parts/*.aux
