# Multiplicative Inequalities and Extremal Bounds for Real-Rooted Polynomials

Osvaldo L. Santos-Pereira

The [expanded manuscript](polynomial_bounds_expanded_engel_corrected.pdf) studies shifted products, endpoint extrema, and coefficient bounds for real-rooted polynomials. This version corrects the attribution of Engel's Problem 72 in the introduction and Appendix A.3.

## Build

From this directory, run the following command with TeX Live and BibTeX installed.

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The numerical verification in Appendix C can be reproduced with Python.

    python -I scripts/verify_joint_endpoint_extrema.py
