"""Render report/report.md -> report/report.pdf with markdown + WeasyPrint.

report.pdf is not tracked in git (it is fully regenerable from report.md);
run ./render_pdf.sh (or this file inside an env with `markdown` + `weasyprint`)
to rebuild it.
"""
from pathlib import Path

import markdown
from weasyprint import HTML

REPORT_DIR = Path(__file__).resolve().parent
SRC = REPORT_DIR / "report.md"
DST = REPORT_DIR / "report.pdf"

CSS = """
@page { size: A4; margin: 2.2cm 2.4cm; @bottom-center { content: counter(page); font-size: 9pt; color: #666; } }
body { font-family: 'DejaVu Serif', serif; font-size: 10pt; line-height: 1.45; color: #111; }
h1 { font-size: 17pt; margin: 0.2em 0 0.4em; }
h2 { font-size: 13.5pt; margin: 1.1em 0 0.4em; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
h3 { font-size: 11.5pt; margin: 1em 0 0.3em; }
p { margin: 0.45em 0; text-align: justify; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.5pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f4f4f4; padding: 6px 8px; font-size: 8.5pt; overflow-x: hidden; white-space: pre-wrap; }
table { border-collapse: collapse; margin: 0.7em 0; font-size: 8.5pt; width: 100%; }
th, td { border: 1px solid #999; padding: 3px 6px; text-align: left; }
th { background: #eee; }
img { max-width: 100%; margin: 0.6em auto; display: block; }
blockquote { margin: 0.6em 1.2em; color: #444; font-style: italic; }
li { margin: 0.2em 0; }
"""

html_body = markdown.markdown(
    SRC.read_text(encoding="utf-8"),
    extensions=["tables", "fenced_code"],
)
doc = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"
HTML(string=doc, base_url=f"{REPORT_DIR}/").write_pdf(str(DST))
print("wrote", DST)
