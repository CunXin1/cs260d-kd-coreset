"""Convert the one-page summary (summary.md) to a Word document with compact, one-page formatting.

    python scripts/md_to_docx.py                        # summary.md -> summary.docx
    python scripts/md_to_docx.py notes.md notes.docx --font_size 11

Handles what summary.md uses: a bold title line, a subtitle line, paragraphs and bullets with **bold** spans,
and pipe tables. Letter paper, 0.6" margins, Calibri.
"""
import argparse
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

p = argparse.ArgumentParser()
p.add_argument("src", nargs="?", default="summary.md")
p.add_argument("dst", nargs="?", default="summary.docx")
p.add_argument("--font_size", type=float, default=10)
args = p.parse_args()

BOLD = re.compile(r"\*\*(.+?)\*\*")


def add_runs(par, text, size=None, bold=False):
    """Add text to a paragraph, turning **x** into bold runs."""
    pos = 0
    for m in BOLD.finditer(text):
        if m.start() > pos:
            r = par.add_run(text[pos:m.start()])
            r.bold = bold
            if size:
                r.font.size = Pt(size)
        r = par.add_run(m.group(1))
        r.bold = True
        if size:
            r.font.size = Pt(size)
        pos = m.end()
    if pos < len(text):
        r = par.add_run(text[pos:])
        r.bold = bold
        if size:
            r.font.size = Pt(size)


def compact(par, before=0, after=3):
    f = par.paragraph_format
    f.space_before, f.space_after, f.line_spacing = Pt(before), Pt(after), 1.0


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.6))
style = doc.styles["Normal"]
style.font.name, style.font.size = "Calibri", Pt(args.font_size)

lines = open(args.src, encoding="utf-8").read().splitlines()
i, first = 0, True
while i < len(lines):
    line = lines[i].rstrip()
    stripped = line.strip()
    if not stripped:
        i += 1
        continue
    if stripped.startswith("|"):  # pipe table
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(cells)
            i += 1
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r, cells in enumerate(rows):
            for c, text in enumerate(cells):
                cell = t.cell(r, c)
                cell.text = ""
                par = cell.paragraphs[0]
                add_runs(par, text, size=args.font_size - 1, bold=(r == 0))
                compact(par, after=0)
                if c:
                    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        compact(doc.add_paragraph(), after=0)
        continue
    if first:  # title
        par = doc.add_paragraph()
        add_runs(par, stripped.strip("*"), size=args.font_size + 3, bold=True)
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        compact(par, after=2)
        first = False
    elif lines[i - 1].strip() == "" and i <= 3:  # subtitle under the title
        par = doc.add_paragraph()
        add_runs(par, stripped, size=args.font_size - 1)
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        compact(par, after=6)
    elif re.fullmatch(r"\*\*[^*]+\*\*", stripped):  # a line that is all bold: section heading
        par = doc.add_paragraph()
        add_runs(par, stripped.strip("*"), size=args.font_size + 1.5, bold=True)
        par.paragraph_format.keep_with_next = True
        compact(par, before=8, after=2)
    elif stripped.startswith("- "):
        par = doc.add_paragraph(style="List Bullet")
        add_runs(par, stripped[2:])
        compact(par, after=2)
    else:
        par = doc.add_paragraph()
        add_runs(par, stripped)
        if line.startswith("  "):  # continuation of a bullet
            par.paragraph_format.left_indent = Inches(0.25)
        compact(par, before=2 if stripped.startswith("**") else 0)
    i += 1

doc.save(args.dst)
words = sum(len(re.sub(r"[*|]", " ", l).split()) for l in lines)
print(f"{args.src} ({words} words) -> {args.dst}")
