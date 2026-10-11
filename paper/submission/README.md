# MTAP submission package

Flattened from `paper/main.tex` by `scripts/build_submission.py`.

Upload:

- `mtap_manuscript.tex` (single file, no `\input`; required by the Springer Nature template)
- `figures/*.pdf` (referenced by `\includegraphics`)
- `sn-jnl.cls`, `sn-mathphys-num.bst` (class and bibliography style)
- `refs.bib`, `main.bbl` (bibliography)

Compile with pdflatex -> bibtex -> pdflatex -> pdflatex.

Before submitting, fill in the author block (name, affiliation, e-mail,
ORCID) in `mtap_manuscript.tex`, which still carries the placeholder
`author@institution.edu`.
