#!/usr/bin/env python3
"""Make paper.pdf from results/WRITEUP.md.

    uv run --no-project --with markdown python scripts/paper.py

Needs the markdown package and a Chrome or Chromium browser (set CHROME to its
path if it is not the macOS default). The browser prints the page to PDF.
"""

import os
import re
import subprocess
import tempfile
from pathlib import Path

import markdown

REPO = Path(__file__).resolve().parent.parent
WEB = "https://github.com/hududed/drivaerml-study/blob/main/"
TITLE = "Which car should we simulate next?"
SUBTITLE = "Surface-pressure models and Bayesian car picking on DrivAerML"
AUTHOR = "Hud Wahab"
DATE = "25 December 2026, later checks added 26 December"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
        @bottom-center { content: counter(page); font: 8pt Arial, sans-serif; color: #666; } }
body { font: 9.6pt/1.45 Arial, "Liberation Sans", sans-serif; color: #222; margin: 0; }
h1 { font-size: 19pt; margin: 0; line-height: 1.2; }
.sub { font-size: 11.5pt; margin: 2pt 0 8pt; }
.by { font-size: 10pt; margin: 0 0 14pt; padding-bottom: 8pt; border-bottom: 0.7pt solid #999; }
h2 { font-size: 13pt; margin: 14pt 0 5pt; }
h3 { font-size: 10.5pt; margin: 11pt 0 4pt; }
h2, h3 { break-after: avoid; }
p, ul, ol { margin: 0 0 6pt; orphans: 3; widows: 3; }
hr { display: none; }
a { color: #2b5f8a; text-decoration: none; overflow-wrap: anywhere; }
figure { margin: 8pt 0 10pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; }
img[src$="surface_pressure.png"] { width: 54%; }
img[src$="shape_comparison.png"] { width: 66%; }
img[src$="related_work_drag_error.png"] { width: 88%; }
img[src$="training_cost.png"] { width: 86%; }
img[src$="split_traps.png"] { width: 90%; }
figcaption { font-size: 8.4pt; line-height: 1.35; color: #444; text-align: left; margin-top: 4pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; line-height: 1.3;
        margin: 4pt 0 8pt; }
th, td { border-bottom: 0.5pt solid #ccc; padding: 2.5pt 4pt; text-align: left;
         vertical-align: top; }
th { border-bottom: 0.9pt solid #222; }
tr, .keep { break-inside: avoid; }
code { font-size: 8.6pt; overflow-wrap: anywhere; }
"""


def body():
    text = (REPO / "results/WRITEUP.md").read_text()
    text = text.split("\n", 1)[1]  # the paper has its own title block
    text = re.sub(r"\nRead time for [^\n]*\n", "\n", text)
    text = text.replace("## The answer in plain words", "## Summary")
    text = text.replace("### Sources", "### References")

    def absolute(match):
        target = match.group(1)
        if target.startswith(("http", "#", "figures/")):
            return match.group(0)
        path = os.path.normpath(os.path.join("results", target))
        return f"]({WEB}{path})"

    text = re.sub(r"\]\(([^)]+)\)", absolute, text)
    # Bare addresses in the reference list become links.
    text = re.sub(r"(?<![(<])(https://[^\s)]+?)(?=[.,;]?(?:\s|$))", r"<\1>", text)
    html = markdown.markdown(text, extensions=["tables", "toc"])
    # A picture and the italic caption under it stay on one page.
    html = re.sub(r"<p>(<img [^>]+>)</p>\s*<p><em>(Figure.*?)</em></p>",
                  r"<figure>\1<figcaption>\2</figcaption></figure>", html, flags=re.S)
    html = re.sub(r"<p>(<img [^>]+>)</p>", r"<figure>\1</figure>", html)
    # Short tables are not split over two pages.
    html = re.sub(r"<table>.*?</table>", lambda m: m.group(0).replace(
        "<table>", '<table class="keep">') if m.group(0).count("<tr>") <= 13 else m.group(0),
        html, flags=re.S)
    return html.replace('src="figures/', f'src="{(REPO / "results/figures").as_uri()}/')


def main():
    page = (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{TITLE} {SUBTITLE}</title>'
            f"<meta name=\"author\" content=\"{AUTHOR}\"><style>{CSS}</style>"
            f'<h1>{TITLE}</h1><p class="sub">{SUBTITLE}</p>'
            f'<p class="by">{AUTHOR}<br>{DATE}<br>Code, scores and data sources: '
            f'<a href="https://github.com/hududed/drivaerml-study">github.com/hududed/drivaerml-study</a></p>{body()}</html>')
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "paper.html"
        source.write_text(page)
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={folder}/profile",
                        f"--print-to-pdf={REPO / 'paper.pdf'}", source.as_uri()],
                       check=True, capture_output=True, timeout=180)
    print(f"wrote {REPO / 'paper.pdf'}")


if __name__ == "__main__":
    main()
