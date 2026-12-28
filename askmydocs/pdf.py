"""Extract selectable text without changing the original PDF bytes."""

from concurrent.futures import ThreadPoolExecutor

import pymupdf


# PyMuPDF requires serialized use. Keep all native objects on the same worker.
_PDF_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf")
MAX_PAGES = 300
MAX_TEXT_BYTES = 2 * 1024 * 1024


def _extract(data: bytes, path: str) -> tuple[str, ...]:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, ValueError) as error:
        raise ValueError(f"{path} is not a readable PDF.") from error
    with document:
        if not document.is_pdf:
            raise ValueError(f"{path} is not a readable PDF.")
        if document.needs_pass:
            raise ValueError(f"Upload an unencrypted PDF for {path}.")
        if len(document) > MAX_PAGES:
            raise ValueError(f"{path} exceeds the {MAX_PAGES}-page PDF limit.")
        pages = []
        size = 0
        for page in document:
            text = page.get_text(sort=True).strip()
            size += len(text.encode("utf-8"))
            if size > MAX_TEXT_BYTES:
                raise ValueError(f"{path} contains too much extracted text. Split the PDF and try again.")
            pages.append(text)
        if not any(pages):
            raise ValueError(f"{path} has no selectable text. Run OCR on the PDF before uploading it.")
    return tuple(pages)


def pdf_pages(data: bytes, path: str) -> tuple[str, ...]:
    return _PDF_WORKER.submit(_extract, data, path).result()
