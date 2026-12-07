"""Package the paper as one self-contained zip (Overleaf/arXiv-ready).

    .venv/Scripts/python.exe scripts/om_package_paper.py

Writes release/where_omission_is_born_paper.zip with main.tex, refs.bib, the compiled main.bbl, every section,
every generated table (incl. macros.tex), every figure, the compiled main.pdf and a README. Build the PDF first
(latexmk -pdf in paper/), so main.bbl and main.pdf match the sources. Entries are written in sorted order with a
fixed timestamp, so the same sources give a byte-identical zip.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "release" / "where_omission_is_born_paper.zip"
PREFIX = "where_omission_is_born_paper/"
STAMP = (2026, 12, 7, 0, 0, 0)

README = """Where Omission Is Born: Matched Probes Find No Encoder-LLM Gap for Object Presence;
Token Coverage Decides What VLMs Miss -- paper source

Contents
  main.tex            top-level LaTeX file
  main.pdf            compiled paper
  refs.bib, main.bbl  bibliography (main.bbl lets the paper build without running BibTeX)
  sections/           abstract, introduction, related work, method, results, limitations, appendix
  tables/             generated tables; macros.tex holds every number quoted in the prose (\\res{model}{key})
  figures/            generated figures

Build
  pdflatex main && bibtex main && pdflatex main && pdflatex main     (or: latexmk -pdf main.tex)
  On Overleaf: upload this zip as a new project; the main document is main.tex.

Venue style
  main.tex uses neurips_2027.sty when it is present next to it and plain article settings otherwise.
  Drop the venue's style file into this folder to build the submission version.

Provenance
  Every table, figure and number is generated from the saved experiment outputs by scripts/om_tables.py and
  scripts/om_report.py (branch `omission`); scripts/om_finalize.sh regenerates all of them from scratch.
"""


def files() -> list[tuple[Path, str]]:
    chosen = [(PAPER / name, name) for name in ("main.tex", "refs.bib", "main.bbl", "main.pdf")]
    for folder, pattern in (("sections", "*.tex"), ("tables", "*.tex"), ("figures", "*.png")):
        chosen += [(p, f"{folder}/{p.name}") for p in sorted((PAPER / folder).glob(pattern))]
    missing = [str(p) for p, _ in chosen if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {missing} (build the paper first)")
    return chosen


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    entries = files()
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        info = zipfile.ZipInfo(PREFIX + "README.txt", STAMP)
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, README)
        for path, name in sorted(entries, key=lambda e: e[1]):
            info = zipfile.ZipInfo(PREFIX + name, STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
    print(f"wrote {OUT.relative_to(ROOT)}: {len(entries) + 1} files, {OUT.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
