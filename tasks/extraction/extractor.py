import os
from markdown_it import MarkdownIt
import tempfile

from common.execution_registry import execution_handler
from common.media_formats import MEDIA_EXTENSIONS
from tasks.extraction.processors.html_processor import process_html
from tasks.extraction.processors.doc_processor import process_doc
from tasks.extraction.processors.pdf_processor import process_pdf
from tasks.extraction.processors.txt_processor import process_txt, process_csv
from tasks.extraction.processors.eml_processor import process_eml
from tasks.extraction.processors.odt_processor import process_odt
from tasks.extraction.processors.media_processor import process_media
from tasks.extraction.processors.mhtml_processor import process_mhtml


def _materialize(content: bytes, extension: str) -> str:
    fd, path = tempfile.mkstemp(suffix=extension)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise
    return path


def _extract_by_extension(payload: dict) -> dict:
    ext = payload["extension"]
    content = (payload.get("_input_artifacts") or {}).get("document")
    if content is None:
        raise ValueError("Extraction step is missing its document artifact")

    if ext in ['.html', '.htm']:
        html_content = content.decode('utf-8', errors='replace')
        return process_html(html_content)
    if ext in ('.txt', '.md', '.csv'):
        text = content.decode('utf-8-sig', errors='replace')
        if ext == '.md':
            parser = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")
            return {"content": parser.render(text)}
        return process_csv(text) if ext == '.csv' else process_txt(text)
    # Una página guardada por el navegador: la página y sus adjuntos en un solo
    # fichero. Se lee del blob como el HTML, sin pasar por disco.
    if ext in ['.mhtml', '.mht']:
        return process_mhtml(content)

    tmp_path = _materialize(content, ext)
    try:
        if ext in ['.doc', '.docx']:
            return process_doc(tmp_path)
        if ext in ['.pdf']:
            return process_pdf(tmp_path)
        if ext in ['.eml']:
            return process_eml(tmp_path)
        if ext in ['.odt']:
            return process_odt(tmp_path)
        if ext in MEDIA_EXTENSIONS:
            return process_media(tmp_path)
        raise ValueError(f"Unsupported file type: {ext}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@execution_handler("document-extraction")
def extract(payload) -> dict:
    return _extract_by_extension(payload)


@execution_handler("indexed-file-extraction")
def extract_indexed_file(payload) -> dict:
    """
    Extracts plain text from an IndexedFile blob.

    Payload keys mirror `document-extraction`:
        - extension (str): file extension including the leading dot.
        - _input_artifacts.document (bytes): file contents.
        - indexedFileId (int): the IndexedFile id (echoed in the response so the
          backend processor knows which row to update).
    """
    result = _extract_by_extension(payload)
    result.setdefault("indexedFileId", payload.get("indexedFileId"))
    return result
