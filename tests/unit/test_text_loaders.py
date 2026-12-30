from pathlib import Path

import pytest
from docx import Document as new_docx
from pptx import Presentation
from pptx.util import Inches

from app.core.errors import ContentExtractionError
from app.rag.text_loaders import TextFileLoader
from tests.files import make_pdf


def test_pdf_keeps_page_numbers(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf(["First page", "", "Third page"]))
    documents = TextFileLoader(path).load()
    assert [d.metadata["location"] for d in documents] == ["page 1", "page 3"]
    assert "Third page" in documents[1].page_content


def test_docx_reads_paragraphs_and_tables_in_order(tmp_path: Path) -> None:
    docx = new_docx()
    docx.add_paragraph("Before")
    table = docx.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Left", "Right"
    docx.add_paragraph("After")
    path = tmp_path / "a.docx"
    docx.save(str(path))
    assert TextFileLoader(path).load()[0].page_content == "Before\nLeft | Right\nAfter"


def test_pptx_reads_text_tables_and_notes(tmp_path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    title, notes = slide.shapes.title, slide.notes_slide.notes_text_frame
    assert title
    assert notes
    title.text, notes.text = "Title", "Note"
    inch = Inches(1)
    slide.shapes.add_table(1, 1, inch, inch, inch, inch).table.cell(0, 0).text = "Cell"
    path = tmp_path / "a.pptx"
    deck.save(str(path))
    document = TextFileLoader(path).load()[0]
    assert document.metadata["location"] == "slide 1"
    assert document.page_content == "Title\nCell\nNote"


@pytest.mark.parametrize("name", ["bad.pdf", "bad.docx", "bad.pptx"])
def test_damaged_file_has_a_clear_error(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"not really this format")
    with pytest.raises(ContentExtractionError, match="damaged"):
        TextFileLoader(path).load()
