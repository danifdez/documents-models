import csv
from html import escape
from io import StringIO


def process_txt(txt_file: str) -> dict:
    # Input is decoded artifact content, including lines that resemble paths.
    return {"content": "".join(
        f"<p>{escape(line, quote=False)}</p>"
        for line in txt_file.splitlines() if line.strip()
    )}


def process_csv(text: str) -> dict:
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = (row for row in csv.reader(StringIO(text, newline=""), dialect) if row)
    header = next(rows, None)
    if not header:
        return {"content": ""}

    def render(row, tag):
        cells = "".join(f"<{tag}>{escape(value)}</{tag}>" for value in row)
        return f"<tr>{cells}</tr>"

    body = "".join(render(row, "td") for row in rows)
    return {"content": f"<table><thead>{render(header, 'th')}</thead><tbody>{body}</tbody></table>"}
