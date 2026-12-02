from pathlib import Path
from io import BytesIO
import re
import unicodedata

from pypdf import PdfReader
from docx import Document

from src.config import (
    SUPPORTED_FILE_TYPES,
    MAX_FILE_SIZE_MB
)


def preprocess_text(text: str) -> str:
    """Apply the same preprocessing used during ML training."""

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF document."""

    reader = PdfReader(BytesIO(file_bytes))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n\n".join(pages)


def extract_docx(file_bytes: bytes) -> str:
    """Extract text from a Microsoft Word document."""

    document = Document(BytesIO(file_bytes))

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    # Extract text from document tables
    for table in document.tables:
        for row in table.rows:
            paragraphs.append(
                " | ".join(cell.text for cell in row.cells)
            )

    return "\n\n".join(paragraphs)


def extract_txt(file_bytes: bytes) -> str:
    """Extract text from a plain text document."""

    try:
        return file_bytes.decode("utf-8-sig")

    except UnicodeDecodeError:
        return file_bytes.decode("cp1252")


def extract_document(
    filename: str,
    file_bytes: bytes
) -> str:
    """Validate and extract text from an uploaded document."""

    extension = Path(filename).suffix.lower().lstrip(".")

    if extension not in SUPPORTED_FILE_TYPES:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024

    if len(file_bytes) > max_bytes:
        raise ValueError(
            f"File exceeds {MAX_FILE_SIZE_MB} MB limit."
        )

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if extension == "pdf":
        text = extract_pdf(file_bytes)

    elif extension == "docx":
        text = extract_docx(file_bytes)

    else:
        text = extract_txt(file_bytes)

    text = preprocess_text(text)

    if not text:
        raise ValueError(
            "No readable text found in the document."
        )

    return text