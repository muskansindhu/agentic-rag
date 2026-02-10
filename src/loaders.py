from __future__ import annotations

from pathlib import Path
from typing import List

import shutil
import subprocess

from .logger import logger
from .models import Document


SUPPORTED_EXTS = {".pdf", ".docx", ".ppt", ".pptx", ".xlsx", ".xlsm", ".txt"}


def load_pdf(path: Path) -> List[Document]:
    docs: List[Document] = []
    text = None

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        try:
            result = subprocess.run(
                [pdftotext, "-layout", str(path), "-"],
                check=True,
                capture_output=True,
            )
            text = result.stdout.decode("utf-8", errors="ignore")
        except Exception as exc:
            logger.warning("pdftotext failed for %s: %s", path, exc)

    if text is None:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            for page_index, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    docs.append(
                        Document(
                            text=page_text,
                            metadata={
                                "source": str(path),
                                "page": page_index + 1,
                                "type": "pdf",
                            },
                        )
                    )
            return docs
        except Exception as exc:
            logger.warning("pypdf failed for %s: %s", path, exc)
            return []

    pages = text.split("\f")
    for page_index, page_text in enumerate(pages, start=1):
        page_text = page_text.strip()
        if not page_text:
            continue
        docs.append(
            Document(
                text=page_text,
                metadata={"source": str(path), "page": page_index, "type": "pdf"},
            )
        )
    return docs


def load_docx(path: Path) -> List[Document]:
    import docx

    file = docx.Document(path)
    paragraphs = [p.text for p in file.paragraphs if p.text.strip()]
    if not paragraphs:
        return []
    text = "\n".join(paragraphs)
    return [
        Document(
            text=text,
            metadata={"source": str(path), "type": "docx"},
        )
    ]


def load_pptx(path: Path) -> List[Document]:
    from pptx import Presentation

    prs = Presentation(path)
    docs: List[Document] = []
    for i, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text = shape.text.strip()
                if text:
                    parts.append(text)
        if parts:
            docs.append(
                Document(
                    text="\n".join(parts),
                    metadata={"source": str(path), "slide": i, "type": "pptx"},
                )
            )
    return docs


def load_excel(path: Path) -> List[Document]:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True)
    docs: List[Document] = []
    for sheet in wb.worksheets:
        rows = []
        for row in sheet.iter_rows(values_only=True):
            values = ["" if v is None else str(v) for v in row]
            if any(v.strip() for v in values):
                rows.append("\t".join(values))
        if rows:
            docs.append(
                Document(
                    text="\n".join(rows),
                    metadata={
                        "source": str(path),
                        "sheet": sheet.title,
                        "type": "excel",
                    },
                )
            )
    return docs


def load_text(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    return [Document(text=text, metadata={"source": str(path), "type": "text"})]


def load_path(path: Path) -> List[Document]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        return []
    try:
        if ext == ".pdf":
            return load_pdf(path)
        if ext == ".docx":
            return load_docx(path)
        if ext in {".ppt", ".pptx"}:
            return load_pptx(path)
        if ext in {".xlsx", ".xlsm"}:
            return load_excel(path)
        if ext == ".txt":
            return load_text(path)
    except Exception as exc:
        logger.warning("Failed to load %s: %s", path, exc)
        return []
    return []


def load_directory(directory: Path) -> List[Document]:
    docs: List[Document] = []
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
            docs.extend(load_path(path))
    return docs
