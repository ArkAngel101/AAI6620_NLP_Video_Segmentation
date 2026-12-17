"""Build the submission files from final_report.md in the Group 9 format
(cover page, Calibri body, Cambria blue headings):

    docs/report/Group_9_AAI6620_FinalProject.docx
    docs/report/Group_9_AAI6620_FinalProject.pdf

    .venv/bin/python docs/report/build_report.py
Needs pandoc + xelatex and the Calibri / Cambria fonts.
"""

import re
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Pt, RGBColor

HERE = Path(__file__).parent
OUT = HERE / "Group_9_AAI6620_FinalProject"
BLUE = RGBColor(0x1F, 0x38, 0x64)
BLUE_HEX = "1F3864"

COVER_TITLE = "15.4 Final Project:"
COVER_SUBTITLE = "Lecture Navigator: Topic Segmentation and Semantic Search for Lecture Video."
COVER_LINES = ["Group - 9", "Bijay Chhetri & Abhishek Thadem", "AAI6620 – NLP",
               "Professor – Mitch Harris", "Northeastern University", "Dec 17th, 2026"]


def body_markdown() -> str:
    md = (HERE / "final_report.md").read_text()
    md = re.sub(r"\A---\n.*?\n---\n", "", md, flags=re.S)       # drop the YAML title block
    md = re.sub(r"^# (.+)$", r"# \1:", md, flags=re.M)            # "1. Problem and motivation:"
    return md


def build_pdf(md: str) -> None:
    cover = "\n".join([
        "```{=latex}",
        r"\begin{titlepage}\centering\vspace*{5cm}",
        r"{\headingfont\color{navy}\fontsize{26}{32}\selectfont\bfseries " + COVER_TITLE + r"\par}\vspace{1cm}",
        r"{\headingfont\color{navy}\LARGE\bfseries " + COVER_SUBTITLE + r"\par}\vspace{1.6cm}",
        r"{\headingfont\color{navy}\Large\bfseries " + r"\\[4pt] ".join(
            line.replace("&", r"\&") for line in COVER_LINES).replace("17th", r"17\textsuperscript{th}") + r"\par}",
        r"\end{titlepage}",
        "```", ""])
    header = "\n".join([
        r"\usepackage{xcolor}\definecolor{navy}{HTML}{" + BLUE_HEX + "}",
        r"\newfontfamily\headingfont{Cambria}",
        r"\usepackage{sectsty}",
        r"\allsectionsfont{\headingfont\color{navy}}",
        r"\subsectionfont{\headingfont\color{navy}\itshape}",
        r"\usepackage{caption}\captionsetup{font={small,it},labelfont={small,it}}",
    ])
    with tempfile.TemporaryDirectory() as tmp:
        hdr = Path(tmp) / "header.tex"
        hdr.write_text(header)
        src = Path(tmp) / "report.md"
        src.write_text(cover + md)
        subprocess.run(["pandoc", str(src), "-o", str(OUT.with_suffix(".pdf")), "--pdf-engine=xelatex",
                        "--resource-path", str(HERE), "-H", str(hdr),
                        "-V", "mainfont=Calibri", "-V", "monofont=DejaVu Sans Mono", "-V", "fontsize=11pt",
                        "-V", "geometry:margin=2.5cm", "-V", "colorlinks=true"], check=True)


def style_docx(path: Path) -> None:
    doc = Document(path)
    st = doc.styles
    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if name in [s.name for s in st]:
            st[name].font.name, st[name].font.size = "Calibri", Pt(11)
    for name, size, italic in (("Heading 1", 16, False), ("Heading 2", 13, True), ("Heading 3", 12, False)):
        f = st[name].font
        f.name, f.size, f.bold, f.italic, f.color.rgb = "Cambria", Pt(size), True, italic, BLUE
        if name == "Heading 2":
            f.underline = True
    for name in ("Table Caption", "Image Caption"):
        if name in [s.name for s in st]:
            st[name].font.italic, st[name].font.size = True, Pt(10)

    first = doc.paragraphs[0]
    def cover(text, size):
        p = first.insert_paragraph_before()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Cambria", Pt(size), True, BLUE
        return p
    for _ in range(8):
        first.insert_paragraph_before()
    cover(COVER_TITLE, 26)
    first.insert_paragraph_before()
    cover(COVER_SUBTITLE, 16)
    first.insert_paragraph_before()
    for line in COVER_LINES:
        cover(line, 14)
    first.insert_paragraph_before().add_run().add_break(WD_BREAK.PAGE)

    for t in doc.tables:                                  # visible grid like the submitted version
        t.style = st["Table Grid"] if "Table Grid" in [s.name for s in st] else t.style
    doc.save(path)


def build_docx(md: str) -> None:
    out = OUT.with_suffix(".docx")
    subprocess.run(["pandoc", "-f", "markdown", "-o", str(out), "--resource-path", str(HERE)],
                   input=md, text=True, check=True)
    style_docx(out)


if __name__ == "__main__":
    md = body_markdown()
    build_pdf(md)
    build_docx(md)
    print("wrote", OUT.with_suffix(".pdf"), "and", OUT.with_suffix(".docx"))
