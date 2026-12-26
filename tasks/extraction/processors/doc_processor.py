from shutil import which
from subprocess import run

from tasks.extraction.processors.txt_processor import process_txt
from tasks.extraction.processors.docling_processor import process_with_docling


def process_doc(file) -> dict:
    if file.lower().endswith('.doc') and which("catdoc"):
        result = run(["catdoc", "-d", "utf-8", file], capture_output=True, timeout=60, check=True)
        return process_txt(result.stdout.decode("utf-8", errors="replace"))
    return process_with_docling(file)
