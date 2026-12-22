"""Turn files into text.

Every failure raises :class:`DataError` so that ingestion can record it and try
the file again next time; returning an empty string for a broken file would
make it look indexed.
"""

from __future__ import annotations

import codecs
import csv
import io
import json
import logging
import posixpath
import re
import shutil
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from artifish.deps import require
from artifish.errors import ArtifishError, DataError, MissingDependencyError

log = logging.getLogger(__name__)

#: Bump when extraction changes enough that existing files should be re-read.
EXTRACTOR_VERSION = 1
MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_UNPACKED_BYTES = 500 * 1024 * 1024
OCR_DPI = 300
OCR_MAX_SIDE = 6000

LEGACY_FORMATS = {".doc": ".docx", ".ppt": ".pptx", ".xls": ".xlsx"}


@dataclass(frozen=True)
class Document:
    """Extracted text. ``headings`` says whether ``#`` lines are headings."""

    text: str
    headings: bool = False
    #: Pages that held no text and could not be read by OCR on this machine.
    unread_pages: int = 0


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in _EXTRACTORS


def extract(path: Path) -> Document:
    """Read ``path``, choosing the parser by suffix."""
    suffix = path.suffix.lower()
    if suffix in LEGACY_FORMATS:
        raise DataError(f"{suffix} files are not supported; convert to {LEGACY_FORMATS[suffix]}")
    extractor = _EXTRACTORS.get(suffix)
    if extractor is None:
        raise DataError(f"'{suffix}' files are not supported")
    try:
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise DataError(
                f"file is {size >> 20} MiB, over the {MAX_FILE_BYTES >> 20} MiB limit; split it"
            )
        document = extractor(path)
    except ArtifishError:
        raise
    except Exception as exc:
        # Parsers raise anything at all on damaged input. One bad file must be
        # reported, not end the run.
        raise DataError(f"could not be read ({type(exc).__name__}: {exc})") from exc
    return Document(_clean(document.text), document.headings, document.unread_pages)


def _clean(text: str) -> str:
    """Drop characters that SQLite, Cassandra or JSON would reject."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n").replace("\0", "")
    return text.encode("utf-8", "replace").decode("utf-8")


# --- plain text -------------------------------------------------------------

_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    # UTF-32-LE starts with the UTF-16-LE mark, so it has to be tested first.
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def decode(data: bytes, name: str, *, declared: str | None = None) -> str:
    """Decode bytes as text and log whenever the encoding had to be guessed."""
    for mark, encoding in _BOMS:
        if data.startswith(mark):
            return data.decode(encoding)
    if b"\0" in data:
        raise DataError("looks like binary data, not text")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    for encoding in filter(None, (declared, "cp1252")):
        try:
            text = data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        log.warning("%s is not UTF-8; read as %s", name, encoding)
        return text
    log.warning("%s is not UTF-8; read as latin-1", name)
    return data.decode("latin-1")


def _read_text(path: Path) -> str:
    return decode(path.read_bytes(), path.name)


def _plain(path: Path) -> Document:
    return Document(_read_text(path))


def _markdown(path: Path) -> Document:
    return Document(_read_text(path), headings=True)


def _csv(path: Path) -> Document:
    text = _read_text(path)
    # csv.Sniffer misjudges quoted text; the most frequent candidate in the
    # first line is right for every ordinary export.
    first = text.partition("\n")[0]
    delimiter = max(",;\t|", key=first.count)
    rows = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    return Document("\n".join(_table_lines(rows)))


def _table_lines(rows: Iterable[Iterable[Any]]) -> Iterator[str]:
    """One line per row, each cell labelled with its column name.

    Rows end up in different chunks, and a row of bare values is meaningless
    without its header. The first row is taken as the header when every cell is
    filled, distinct and does not start with a digit.
    """
    header: list[str] | None = None
    for number, row in enumerate(rows):
        cells = ["" if cell is None else " ".join(str(cell).split()) for cell in row]
        if number == 0 and _is_header(cells):
            header = cells
            yield " | ".join(cells)
        elif any(cells):
            names = header or []
            yield " | ".join(
                f"{names[i]}: {cell}" if i < len(names) else cell
                for i, cell in enumerate(cells)
                if cell
            )


def _is_header(cells: list[str]) -> bool:
    return (
        len(cells) > 1
        and len(set(cells)) == len(cells)
        and all(cell and not cell[0].isdigit() for cell in cells)
    )


def _json(path: Path) -> Document:
    text = _read_text(path)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        # Log exports are often JSON Lines with a .json name.
        try:
            value = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError:
            value = None
        if not value:
            raise DataError(f"invalid JSON at line {exc.lineno}: {exc.msg}") from exc
    # A blank line between records lets the chunker keep each record whole.
    records = value if isinstance(value, list) else [value]
    return Document("\n\n".join(json.dumps(r, indent=2, ensure_ascii=False) for r in records))


# --- HTML -------------------------------------------------------------------

_SKIP = {"script", "style", "template"}
_HEADINGS = {"title": 1, **{f"h{n}": n for n in range(1, 7)}}
_PARAGRAPHS = {
    *("p", "div", "section", "article", "header", "footer", "main", "nav", "aside", "table"),
    *("ul", "ol", "dl", "pre", "blockquote", "figure", "form", "body", *_HEADINGS),
}
_LINES = {"br", "li", "tr", "dt", "dd", "caption", "figcaption", "option"}
_META_CHARSET = re.compile(rb"""charset\s*=\s*["']?([\w.:-]+)""", re.IGNORECASE)


class _HtmlText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out = [""]
        self._skip = 0
        self._pre = 0
        # Set between a heading tag and its first text, so that an empty or
        # image-only heading leaves no stray '#'.
        self._heading = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self._skip += 1
        elif tag == "pre":
            # Fenced, so that a '# comment' inside code is not taken for a heading.
            self._out.append("\n\n```\n")
            self._pre += 1
        elif tag in _PARAGRAPHS:
            self._out.append("\n\n")
            self._heading = _HEADINGS.get(tag, 0)
        elif tag in _LINES:
            self._out.append("\n- " if tag == "li" else "\n")
        elif tag in {"td", "th"} and not self._at_line_start():
            self._out.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "pre" and self._pre:
            self._out.append("\n```\n\n")
            self._pre -= 1
        elif tag in _PARAGRAPHS:
            self._out.append("\n\n")
            self._heading = 0

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if not self._pre:
            data = re.sub(r"\s+", " ", data)
            if self._at_line_start():
                data = data.lstrip()
        if not data:
            return
        if self._heading:
            data = "#" * self._heading + " " + data
            self._heading = 0
        self._out.append(data)

    def _at_line_start(self) -> bool:
        return self._out[-1].endswith(("\n", "\n- "))

    def text(self) -> str:
        self.close()
        text = re.sub(r"[ \t]+\n", "\n", "".join(self._out))
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_to_text(markup: str) -> str:
    """Readable text with ``#`` headings and one line per list item or table row."""
    parser = _HtmlText()
    parser.feed(markup)
    return parser.text()


def _decode_html(data: bytes, name: str) -> str:
    match = _META_CHARSET.search(data[:4096])
    return decode(data, name, declared=match[1].decode("ascii") if match else None)


def _html(path: Path) -> Document:
    return Document(html_to_text(_decode_html(path.read_bytes(), path.name)), headings=True)


# --- zip containers ---------------------------------------------------------


def _check_archive(path: Path) -> None:
    """Refuse archives that expand to an unreasonable size.

    The sizes in the directory can lie, but ``zipfile`` never yields more than
    the declared size for a member, so the total is a real upper bound.
    """
    with zipfile.ZipFile(path) as archive:
        total = sum(info.file_size for info in archive.infolist())
    if total > MAX_UNPACKED_BYTES:
        raise DataError(
            f"expands to {total >> 20} MiB, over the {MAX_UNPACKED_BYTES >> 20} MiB limit"
        )


class _Tags(HTMLParser):
    """Collects the elements of a small XML file.

    Using the HTML parser for EPUB metadata means entity expansion attacks do
    not apply: it has no concept of a document type definition.
    """

    def __init__(self, markup: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag.rpartition(":")[2], {k: v or "" for k, v in attrs}))

    def named(self, name: str) -> list[dict[str, str]]:
        return [attrs for tag, attrs in self.tags if tag == name]


def _epub(path: Path) -> Document:
    _check_archive(path)
    with zipfile.ZipFile(path) as archive:

        def read(name: str) -> str:
            return _decode_html(archive.read(name), f"{path.name}:{name}")

        roots = _Tags(read("META-INF/container.xml")).named("rootfile")
        if not roots:
            raise DataError("not a valid EPUB: no package document")
        package = roots[0].get("full-path", "")
        tags = _Tags(read(package))
        hrefs = {item.get("id", ""): item.get("href", "") for item in tags.named("item")}
        spine = [item.get("idref") for item in tags.named("itemref")]
        chapters = [hrefs[ref] for ref in spine if ref in hrefs]
        base = posixpath.dirname(package)
        texts = [
            html_to_text(read(posixpath.normpath(posixpath.join(base, unquote(href)))))
            for href in chapters
        ]
    if not texts:
        raise DataError("not a valid EPUB: the reading order is empty")
    return Document("\n\n".join(filter(None, texts)), headings=True)


def _docx(path: Path) -> Document:
    docx = require("docx", extra="rag")
    _check_archive(path)
    with path.open("rb") as handle:
        return Document("\n\n".join(_docx_blocks(docx.Document(handle))), headings=True)


def _docx_blocks(container: Any) -> Iterator[str]:
    """Paragraphs and tables in document order, for a document or a cell."""
    for block in container.iter_inner_content():
        if hasattr(block, "rows"):
            rows = [_docx_row(row) for row in block.rows]
            yield "\n".join(_table_lines(rows))
            continue
        text = block.text.strip()
        if text:
            style = (block.style.name or "") if block.style is not None else ""
            level = re.fullmatch(r"Heading ([1-6])", style)
            marker = "# " if style == "Title" else f"{'#' * int(level[1])} " if level else ""
            yield marker + text


def _docx_row(row: Any) -> list[str]:
    cells: list[str] = []
    previous = None
    for cell in row.cells:
        # A merged cell is reported once per column it spans.
        if cell._tc is not previous:
            cells.append(" ".join(_docx_blocks(cell)))
        previous = cell._tc
    return cells


def _pptx(path: Path) -> Document:
    pptx = require("pptx", extra="rag")
    _check_archive(path)
    parts: list[str] = []
    with path.open("rb") as handle:
        for number, slide in enumerate(pptx.Presentation(handle).slides, start=1):
            title = slide.shapes.title
            name = " ".join(title.text_frame.text.split()) if title is not None else ""
            body = [
                text
                for shape in slide.shapes
                if title is None or shape.shape_id != title.shape_id
                for text in _pptx_shape(shape)
            ]
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                body += [f"Notes: {notes}"] if notes else []
            if name or body:
                parts += [f"## Slide {number}: {name}".rstrip(": "), *body]
    return Document("\n\n".join(parts), headings=True)


def _pptx_shape(shape: Any) -> Iterator[str]:
    if hasattr(shape, "shapes"):
        for member in shape.shapes:
            yield from _pptx_shape(member)
    elif getattr(shape, "has_table", False):
        rows = ([cell.text_frame.text for cell in row.cells] for row in shape.table.rows)
        yield "\n".join(_table_lines(rows))
    elif shape.has_text_frame and shape.text_frame.text.strip():
        # A vertical tab is PowerPoint's line break within a paragraph.
        yield shape.text_frame.text.replace("\v", "\n").strip()


def _xlsx(path: Path) -> Document:
    openpyxl = require("openpyxl", extra="rag")
    _check_archive(path)
    parts: list[str] = []
    with path.open("rb") as handle:
        book = openpyxl.load_workbook(handle, read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                # Some programs record a size of one cell whatever the sheet
                # holds, and reading would stop there.
                sheet.reset_dimensions()
                lines = "\n".join(_table_lines(sheet.iter_rows(values_only=True)))
                if lines:
                    parts += [f"## {sheet.title}", lines]
        finally:
            book.close()
    return Document("\n\n".join(parts), headings=True)


# --- PDF --------------------------------------------------------------------


def _pdf(path: Path) -> Document:
    pypdf = require("pypdf", extra="rag")
    with path.open("rb") as handle:
        reader = pypdf.PdfReader(handle)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DataError("password protected; save an unprotected copy")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    blank = [number for number, text in enumerate(pages) if not text]
    if blank and ocr_available():
        for number, text in zip(blank, _ocr_pages(path, blank), strict=True):
            pages[number] = text
        blank = []
    if blank and len(blank) == len(pages):
        raise DataError(
            "no page contains text, so it is probably a scan; install the tesseract "
            "program and run: pip install 'artifish[ocr]'"
        )
    if blank:
        log.warning("%s: %d of %d pages contain no text", path.name, len(blank), len(pages))
    return Document("\n\n".join(filter(None, pages)), unread_pages=len(blank))


def ocr_available() -> bool:
    """Whether scanned pages can be read on this machine."""
    try:
        require("pypdfium2", extra="ocr")
        tesseract = require("pytesseract", extra="ocr").pytesseract.tesseract_cmd
    except MissingDependencyError:
        return False
    return shutil.which(tesseract) is not None


def _ocr_pages(path: Path, numbers: list[int]) -> Iterator[str]:
    pdfium = require("pypdfium2", extra="ocr")
    pytesseract = require("pytesseract", extra="ocr")
    log.info("%s: reading %d pages with OCR", path.name, len(numbers))
    pdf = pdfium.PdfDocument(path)
    try:
        for number in numbers:
            page = pdf[number]
            # A page can declare any size, so cap the bitmap it is drawn into.
            scale = min(OCR_DPI / 72, OCR_MAX_SIDE / max(1.0, *page.get_size()))
            yield pytesseract.image_to_string(page.render(scale=scale).to_pil()).strip()
    finally:
        pdf.close()


_EXTRACTORS: dict[str, Callable[[Path], Document]] = {
    ".txt": _plain,
    ".log": _plain,
    ".md": _markdown,
    ".csv": _csv,
    ".json": _json,
    ".html": _html,
    ".htm": _html,
    ".pdf": _pdf,
    ".docx": _docx,
    ".pptx": _pptx,
    ".xlsx": _xlsx,
    ".epub": _epub,
}
