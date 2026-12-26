#!/bin/sh
# Builds bounded_interior.pdf; stops on a TeX error and prints open references, wide lines.
cd "$(dirname "$0")" || exit 1
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error bounded_interior.tex >/dev/null || { grep -A4 '^!' bounded_interior.log; exit 1; }; done
grep -E 'undefined|multiply|Overfull|Rerun to' bounded_interior.log; rm -f bounded_interior.aux bounded_interior.out bounded_interior.log parts/*.aux
