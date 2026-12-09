"""md 문서를 같은 이름의 pdf로 만든다 (md가 원본, pdf는 옆에 둔다).

사용: .venv-kvpress/bin/python docs/md2pdf.py docs/reports/thinkv_gap_analysis.md [다른.md ...]
필요: markdown-it-py(가상환경에 이미 있다), Google Chrome. 글꼴은 시스템 글꼴만 쓴다(네트워크 없음).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: A4; margin: 14mm 13mm; }
body { font: 10pt/1.55 "Apple SD Gothic Neo", "Noto Sans KR", sans-serif; color: #1c1c1c; word-break: keep-all; overflow-wrap: break-word; }
h1 { font-size: 17pt; margin: 1.3em 0 .5em; border-bottom: 2px solid #333; padding-bottom: .2em; }
h2 { font-size: 13pt; margin: 1.4em 0 .4em; border-bottom: 1px solid #bbb; padding-bottom: .15em; }
h3 { font-size: 11pt; margin: 1.2em 0 .3em; }
h1, h2, h3 { break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: .6em 0 1em; font-size: 8.5pt; line-height: 1.4; }
th, td { border: 1px solid #bbb; padding: 3px 5px; vertical-align: top; text-align: left; }
th { background: #eee; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
code { font: 0.9em "SF Mono", Menlo, monospace; background: #f1f1f1; padding: 0 2px; border-radius: 2px; }
pre { background: #f1f1f1; padding: 8px; font-size: 8.5pt; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
hr { border: 0; border-top: 1px solid #999; margin: 1.6em 0; }
ul, ol { padding-left: 1.4em; }
li { margin: .15em 0; }
"""


def convert(md: Path) -> Path:
    body = MarkdownIt("commonmark").enable("table").render(md.read_text(encoding="utf-8"))
    html = (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><base href="{md.parent.resolve().as_uri()}/">'
            f"<title>{md.stem}</title><style>{CSS}</style></head><body>{body}</body></html>")
    pdf = md.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={tmp}/profile", f"--print-to-pdf={pdf.resolve()}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
    assert pdf.stat().st_size > 1000, f"pdf가 만들어지지 않았다: {pdf}"
    return pdf


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(convert(Path(arg)))
