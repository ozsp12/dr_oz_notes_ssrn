#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error Lie_Symmetries_of_Lorentz_Equations_v19.tex
bibtex Lie_Symmetries_of_Lorentz_Equations_v19
pdflatex -interaction=nonstopmode -halt-on-error Lie_Symmetries_of_Lorentz_Equations_v19.tex
pdflatex -interaction=nonstopmode -halt-on-error Lie_Symmetries_of_Lorentz_Equations_v19.tex
pdflatex -interaction=nonstopmode -halt-on-error Lie_Symmetries_of_Lorentz_Equations_v19.tex
