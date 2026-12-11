# Figures

- `fig3_complexity_expressiveness.tex`: TikZ/pgfplots source of Fig. 3, as in the paper.
  Every coordinate is checked against `data/results/` by `scripts/verify_reproduction.py`.
- `tg_colors.tex`: colour definitions (Wong colour-blind-safe palette) used by the figure.

`scripts/make_figures.py` renders the same figure with matplotlib into `assets/fig3.png` and
`assets/fig3.pdf`. To compile the TikZ version, `\input{figures/fig3_complexity_expressiveness.tex}` from the
repository root in a document that loads `pgfplots` with `\usepgfplotslibrary{groupplots}` and
`\usetikzlibrary{calc}` (the file contains its own `tikzpicture`).
