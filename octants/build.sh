#!/bin/sh
# Builds rounded_octants.pdf; stops on a TeX error and prints open references, wide lines.
cd "$(dirname "$0")" || exit 1
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error rounded_octants.tex >/dev/null || { grep -A4 '^!' rounded_octants.log; exit 1; }; done
grep -E 'undefined|multiply|Overfull|Rerun to' rounded_octants.log; rm -f rounded_octants.aux rounded_octants.out rounded_octants.log parts/*.aux
