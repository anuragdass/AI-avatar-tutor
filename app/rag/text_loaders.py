"""Extract text from documents, keeping where each part came from."""

from collections.abc import Callable, Iterator
from pathlib import Path

from docx import Document as open_docx
from docx.table import Table
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pptx import Presentation
from pptx.shapes.autoshape import Shape
from pptx.shapes.graphfrm import GraphicFrame
from pypdf import PdfReader

from app.core.errors import ContentExtractionError
from app.rag.files import file_extension

Section = tuple[str, str | None]  # text, location


def _read_pdf(path: Path) -> Iterator[Section]:
    for number, page in enumerate(PdfReader(path).pages, start=1):
        yield page.extract_text(), f"page {number}"


def _read_docx(path: Path) -> Iterator[Section]:
    parts: list[str] = []
    for block in open_docx(str(path)).iter_inner_content():
        if isinstance(block, Table):
            parts.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
        else:
            parts.append(block.text)
    yield "\n".join(parts), None


def _read_pptx(path: Path) -> Iterator[Section]:
    for number, slide in enumerate(Presentation(str(path)).slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if isinstance(shape, Shape):
                parts.append(shape.text_frame.text)
            elif isinstance(shape, GraphicFrame) and shape.has_table:
                table = shape.table
                parts.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        if slide.has_notes_slide and (notes := slide.notes_slide.notes_text_frame):
            parts.append(notes.text)
        yield "\n".join(parts), f"slide {number}"


def _read_plain(path: Path) -> Iterator[Section]:
    yield path.read_text(encoding="utf-8-sig", errors="replace"), None


_READERS: dict[str, Callable[[Path], Iterator[Section]]] = {
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".pptx": _read_pptx,
    ".txt": _read_plain,
    ".md": _read_plain,
}


class TextFileLoader(BaseLoader):
    def __init__(self, path: Path) -> None:
        self._path = path

    def lazy_load(self) -> Iterator[Document]:
        reader = _READERS[file_extension(self._path.name)]
        try:
            for text, location in reader(self._path):
                if text.strip():
                    metadata = {"location": location} if location else {}
                    yield Document(page_content=text, metadata=metadata)
        except Exception as exc:  # parsers raise many unrelated types on damaged files
            raise ContentExtractionError("The file is damaged or password protected.") from exc
