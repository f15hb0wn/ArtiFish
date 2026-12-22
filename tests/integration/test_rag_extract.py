"""Extraction from PDF and Office files, using the real parsers."""

from __future__ import annotations

import shutil
import zipfile

import pytest

from artifish.errors import DataError
from artifish.rag import extract as extract_module
from artifish.rag.extract import extract, ocr_available

pytestmark = pytest.mark.integration


def pdf(path, *pages: str):
    """A minimal PDF with one line of text per page; an empty string is a blank page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids = []
    for text in pages:
        stream = f"BT /F1 24 Tf 40 100 Td ({text}) Tj ET" if text else ""
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objects)} 0 R >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    body, offsets = "%PDF-1.4\n", []
    for number, value in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{value}\nendobj\n"
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    start = len(body)
    body += (
        f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    )
    path.write_text(body, encoding="latin-1")
    return path


# --- PDF --------------------------------------------------------------------


@pytest.fixture
def no_ocr(monkeypatch):
    monkeypatch.setattr(extract_module, "ocr_available", lambda: False)


def test_every_pdf_page_is_read(tmp_path, no_ocr, caplog):
    pytest.importorskip("pypdf")
    document = extract(pdf(tmp_path / "a.pdf", "First page", "", "Last page"))
    assert document.text == "First page\n\nLast page"
    assert document.unread_pages == 1
    assert "1 of 3 pages contain no text" in caplog.text


def test_a_scan_without_ocr_is_a_failure_with_advice(tmp_path, no_ocr):
    pytest.importorskip("pypdf")
    with pytest.raises(DataError, match=r"artifish\[ocr\]"):
        extract(pdf(tmp_path / "a.pdf", "", ""))


def test_ocr_fills_in_only_the_blank_pages(tmp_path, monkeypatch):
    pytest.importorskip("pypdf")
    monkeypatch.setattr(extract_module, "ocr_available", lambda: True)
    monkeypatch.setattr(
        extract_module, "_ocr_pages", lambda _path, numbers: (f"scan {n}" for n in numbers)
    )
    document = extract(pdf(tmp_path / "a.pdf", "", "typed", ""))
    assert document.text == "scan 0\n\ntyped\n\nscan 2"
    assert document.unread_pages == 0


def test_encrypted_and_damaged_pdfs_are_reported(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter(clone_from=pdf(tmp_path / "a.pdf", "secret"))
    writer.encrypt("password", algorithm="RC4-128")
    writer.write(tmp_path / "locked.pdf")
    with pytest.raises(DataError, match="password"):
        extract(tmp_path / "locked.pdf")
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4\ngarbage")
    with pytest.raises(DataError, match="could not be read"):
        extract(tmp_path / "bad.pdf")


@pytest.mark.skipif(
    not ocr_available() or shutil.which("tesseract") is None, reason="needs the ocr extra"
)
def test_real_ocr_reads_an_image_page(tmp_path):
    pytest.importorskip("pypdf")
    image = pytest.importorskip("PIL.Image")
    import pypdfium2

    source = pypdfium2.PdfDocument(pdf(tmp_path / "text.pdf", "Quarterly incident report"))
    picture = source[0].render(scale=4).to_pil()
    assert isinstance(picture, image.Image)
    picture.convert("RGB").save(tmp_path / "scan.pdf", resolution=288)
    assert "Quarterly incident report" in extract(tmp_path / "scan.pdf").text


# --- Office -----------------------------------------------------------------


def test_docx_keeps_order_headings_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_heading("Runbook", 0)
    document.add_heading("Access", 1)
    document.add_paragraph("Before the table.")
    table = document.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, [("Host", "Owner"), ("web-1", "Ana")], strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    merged = document.add_table(rows=1, cols=3)
    merged.cell(0, 0).merge(merged.cell(0, 2)).text = "Spans 3"
    document.add_paragraph("After the table.")
    document.save(tmp_path / "a.docx")
    assert extract(tmp_path / "a.docx").text == (
        "# Runbook\n\n# Access\n\nBefore the table.\n\nHost | Owner\nHost: web-1 | Owner: Ana"
        "\n\nSpans 3\n\nAfter the table."
    )


def test_pptx_reads_groups_tables_and_notes(tmp_path):
    pptx = pytest.importorskip("pptx")
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Plan"
    slide.placeholders[1].text = "Point one\nPoint two"
    box = slide.shapes.add_group_shape().shapes.add_textbox(0, 0, 10, 10)
    box.text_frame.text = "Grouped"
    table = slide.shapes.add_table(2, 2, 0, 0, 10, 10).table
    for index, value in enumerate(["Step", "State", "scan", "done"]):
        table.cell(index // 2, index % 2).text = value
    slide.notes_slide.notes_text_frame.text = "Mention the budget"
    deck.slides.add_slide(deck.slide_layouts[6])
    deck.save(tmp_path / "a.pptx")
    text = extract(tmp_path / "a.pptx").text
    assert text.startswith("## Slide 1: Plan\n\nPoint one\nPoint two")
    assert "Grouped" in text
    assert "Step: scan | State: done" in text
    assert "Notes: Mention the budget" in text
    assert "Slide 2" not in text


def test_xlsx_reads_every_sheet(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.title = "Hosts"
    book.active.append(["host", "cpu"])
    book.active.append(["web-1", 8])
    book.active.append([None, None])
    other = book.create_sheet("Notes")
    other["C3"] = "far away"
    book.create_sheet("Empty")
    book.save(tmp_path / "a.xlsx")
    assert extract(tmp_path / "a.xlsx").text == (
        "## Hosts\n\nhost | cpu\nhost: web-1 | cpu: 8\n\n## Notes\n\nfar away"
    )


@pytest.mark.parametrize("size", ["A1", "A1:A3", "B2:B2"])
def test_xlsx_with_a_wrong_recorded_size_is_read_completely(tmp_path, size):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["host", "owner"])
    for number in range(5):
        book.active.append([f"srv{number}", f"team{number}"])
    book.save(tmp_path / "right.xlsx")
    with (
        zipfile.ZipFile(tmp_path / "right.xlsx") as right,
        zipfile.ZipFile(tmp_path / "wrong.xlsx", "w") as wrong,
    ):
        for name in right.namelist():
            data = right.read(name)
            if name == "xl/worksheets/sheet1.xml":
                assert b'<dimension ref="A1:B6"' in data
                data = data.replace(b'ref="A1:B6"', f'ref="{size}"'.encode())
            wrong.writestr(name, data)
    text = extract(tmp_path / "wrong.xlsx").text
    assert "host: srv4 | owner: team4" in text
    assert text == extract(tmp_path / "right.xlsx").text


@pytest.mark.parametrize("name", ["a.docx", "a.pptx", "a.xlsx"])
def test_damaged_office_files_are_reported(tmp_path, name):
    pytest.importorskip({"docx": "docx", "pptx": "pptx", "xlsx": "openpyxl"}[name[2:]])
    (tmp_path / name).write_bytes(b"PK\x03\x04 truncated")
    with pytest.raises(DataError, match="could not be read"):
        extract(tmp_path / name)
