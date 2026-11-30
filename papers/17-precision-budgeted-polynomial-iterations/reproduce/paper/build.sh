#!/bin/sh
# Build the manuscript (TMLR style, anonymous submission). Needs pdflatex + bibtex.
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
rm -f main.aux main.log main.out main.blg
echo "built main.pdf"
