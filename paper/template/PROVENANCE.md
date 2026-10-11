# Springer Nature LaTeX template (provenance)

`../sn-jnl.cls` and `../sn-mathphys-num.bst` are the Springer Nature journal
LaTeX template files, used here because *Multimedia Tools and Applications*
(Springer) recommends this template and asks for numbered references in square
brackets. The class carries the LaTeX Project Public License (LPPL 1.3c or
later), which permits redistribution.

The files were fetched on 2026-10-11 from the mirror
`DanySK/template-latex-springer-nature-sn-jnl`, which redistributes the official
v3 (October 2023) template package.

| file | role |
| --- | --- |
| `sn-jnl.cls` (in `paper/`) | document class, must sit next to `main.tex` |
| `sn-mathphys-num.bst` (in `paper/`) | numbered reference style (Math/Physical Sciences) |
| `template/sn-article.tex` | official sample manuscript (reference only) |
| `template/sn-bibliography.bib` | sample bibliography (reference only) |
| `template/sn-basic.bst` | basic Springer Nature style (not used) |

If Springer publishes a newer revision, replace the two files in `paper/` and
recompile; nothing in this project depends on class internals except the `table`
environment behaviour documented in `scripts/make_paper_tables.py`.
