"""把 paper/ 下的分文件工程平铺成一个可提交的 MTAP 稿件。

为什么需要：Springer Nature 模板明确要求"不要把正文拆成多个 .tex 用 \\input 引入，
投稿时提交单个 .tex 文件；图片以单独文件附上"。开发时保留分文件（便于维护和让脚本
生成表格），投稿时用这个脚本生成平铺版本。

用法：python scripts/build_submission.py
产出：paper/submission/
        mtap_manuscript.tex   （所有 \\input 已内联，图片仍是 \\includegraphics）
        figures/*.pdf         （正文引用的图）
        refs.bib / main.bbl   （参考文献源与编译好的 bbl）
        sn-jnl.cls / sn-mathphys-num.bst
        README.md             （上传清单与编译步骤）
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = PAPER / "submission"

INPUT_RE = re.compile(r"^[ \t]*\\input\{([^}]+)\}[ \t]*$", re.M)
GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def inline(text: str, depth: int = 0) -> str:
    """把 \\input{...} 递归替换成文件内容（相对 paper/ 解析）。"""
    if depth > 8:
        raise RuntimeError("\\input 嵌套过深，可能是循环引用")

    def repl(match: re.Match) -> str:
        rel = match.group(1).strip()
        path = PAPER / (rel if rel.endswith(".tex") else rel + ".tex")
        if not path.exists():
            raise FileNotFoundError(f"找不到被引用的文件：{path}")
        body = path.read_text(encoding="utf-8")
        # 分节文件里再嵌表格时，保留一层缩进便于阅读
        body = inline(body, depth + 1)
        return f"%% >>> inlined from {rel}\n{body}\n%% <<< end {rel}"

    return INPUT_RE.sub(repl, text)


def main() -> int:
    src = (PAPER / "main.tex").read_text(encoding="utf-8")
    flat = inline(src)
    leftover = INPUT_RE.findall(flat)
    if leftover:
        print(f"仍残留 \\input：{leftover}", file=sys.stderr)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mtap_manuscript.tex").write_text(flat, encoding="utf-8")

    figs = sorted({m.group(1).strip() for m in GRAPHICS_RE.finditer(flat)})
    figdir = OUT / "figures"
    if figdir.exists():
        shutil.rmtree(figdir)
    figdir.mkdir(parents=True)
    missing = []
    for name in figs:
        pdf = PAPER / "figures" / f"{name}.pdf"
        if pdf.exists():
            shutil.copy2(pdf, figdir / pdf.name)
        else:
            missing.append(name)
    for extra in ("sn-jnl.cls", "sn-mathphys-num.bst", "refs.bib"):
        if (PAPER / extra).exists():
            shutil.copy2(PAPER / extra, OUT / extra)
    # 已编译出的 .bbl：投稿时跟着源码一起交，审稿端就不必自己跑 bibtex。
    # 注意 bbl 的文件名必须与主 .tex 同名，否则 LaTeX 不会去读它。
    bbl_main = PAPER / "main.bbl"
    if bbl_main.exists():
        shutil.copy2(bbl_main, OUT / "main.bbl")
        shutil.copy2(bbl_main, OUT / "mtap_manuscript.bbl")

    (OUT / "README.md").write_text(
        "# MTAP submission package\n\n"
        f"Flattened from `paper/main.tex` by `scripts/build_submission.py`.\n\n"
        "Upload:\n\n"
        "- `mtap_manuscript.tex` (single file, no `\\input`; required by the Springer"
        " Nature template)\n"
        "- `figures/*.pdf` (referenced by `\\includegraphics`)\n"
        "- `sn-jnl.cls`, `sn-mathphys-num.bst` (class and bibliography style)\n"
        "- `refs.bib`, `main.bbl` (bibliography)\n\n"
        "Compile with pdflatex -> bibtex -> pdflatex -> pdflatex.\n\n"
        "Before submitting, fill in the author block (name, affiliation, e-mail,\n"
        "ORCID) in `mtap_manuscript.tex`, which still carries the placeholder\n"
        "`author@institution.edu`.\n",
        encoding="utf-8",
    )
    print(f"写入 {OUT / 'mtap_manuscript.tex'}（{len(flat.splitlines())} 行）")
    print(f"图片 {len(figs) - len(missing)} 个 → {figdir}")
    if missing:
        print(f"缺少图片文件：{missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
