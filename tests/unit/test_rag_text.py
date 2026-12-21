"""Extraction from text formats, and chunking."""

from __future__ import annotations

import json
import logging
import zipfile
from itertools import pairwise

import pytest

from artifish.errors import ConfigError, DataError
from artifish.rag import extract as extract_module
from artifish.rag.chunk import chunk_text
from artifish.rag.extract import extract, html_to_text


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


# --- extraction -------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ("héllo".encode(), "héllo"),
        ("héllo".encode("utf-8-sig"), "héllo"),
        ("héllo".encode("utf-16"), "héllo"),
        ("héllo".encode("utf-32"), "héllo"),
    ],
)
def test_unicode_text_is_read_silently(tmp_path, caplog, data, expected):
    assert extract(write(tmp_path, "a.txt", data)).text == expected
    assert not caplog.records


def test_guessed_encoding_is_logged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert extract(write(tmp_path, "a.log", "“quoted” é".encode("cp1252"))).text == "“quoted” é"
        assert extract(write(tmp_path, "b.log", b"\x81\xe9")).text == "\x81é"
    assert "a.log is not UTF-8; read as cp1252" in caplog.text
    assert "b.log is not UTF-8; read as latin-1" in caplog.text


def test_binary_data_is_not_indexed_as_text(tmp_path):
    with pytest.raises(DataError, match="binary"):
        extract(write(tmp_path, "a.txt", b"MZ\x00\x01\x02"))


def test_csv_rows_carry_their_column_names(tmp_path):
    path = write(tmp_path, "a.csv", 'host;note\nweb-1;"down; since\n9"\n;only note\n')
    assert extract(path).text.splitlines() == [
        "host | note",
        "host: web-1 | note: down; since 9",
        "note: only note",
    ]


def test_csv_without_a_header_keeps_its_first_row(tmp_path):
    path = write(tmp_path, "a.csv", "10.0.0.1,ok\n10.0.0.2,bad\n")
    assert extract(path).text == "10.0.0.1 | ok\n10.0.0.2 | bad"


def test_json_records_and_json_lines(tmp_path):
    rows = [{"a": "é"}, {"b": [1]}]
    expected = "\n\n".join(json.dumps(row, indent=2, ensure_ascii=False) for row in rows)
    assert extract(write(tmp_path, "a.json", json.dumps(rows))).text == expected
    lines = "\n".join(json.dumps(row) for row in rows)
    assert extract(write(tmp_path, "b.json", lines)).text == expected
    with pytest.raises(DataError, match="line 1"):
        extract(write(tmp_path, "c.json", "{nope"))


def test_html_structure_survives_and_scripts_do_not():
    text = html_to_text(
        "<html><head><title>Guide</title><style>p{}</style><script>alert('x<p>')</script></head>"
        "<body><h2>Set <b>up</b></h2>\n <p>One &amp;\n two</p><h3><img></h3>"
        "<ul><li>first<li>second</ul><table><tr><td>a</td><td>b</td></tr></table>"
        "<pre>if x:\n    # run\n    y</pre>tail"
    )
    assert text == (
        "# Guide\n\n## Set up\n\nOne & two\n\n- first\n- second\n\na | b\n\n"
        "```\nif x:\n    # run\n    y\n```\n\ntail"
    )


def test_html_uses_its_declared_encoding(tmp_path):
    page = '<meta charset="shift_jis"><p>日本</p>'.encode("shift_jis")
    assert extract(write(tmp_path, "a.htm", page)).text == "日本"


def epub(tmp_path, *, spine=("two", "one")):
    path = tmp_path / "book.epub"
    with zipfile.ZipFile(path, "w") as book:
        book.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>',
        )
        refs = "".join(f'<opf:itemref idref="{name}"/>' for name in spine)
        book.writestr(
            "OPS/book.opf",
            '<opf:package><opf:manifest><opf:item id="one" href="text/ch%201.xhtml"/>'
            '<opf:item id="two" href="ch2.xhtml"/></opf:manifest>'
            f"<opf:spine>{refs}</opf:spine></opf:package>",
        )
        book.writestr("OPS/text/ch 1.xhtml", "<html><head><title/></head><h1>First</h1></html>")
        book.writestr("OPS/ch2.xhtml", "<html><script/><h1>Second</h1><p>words</p></html>")
    return path


def test_epub_follows_the_reading_order(tmp_path):
    assert extract(epub(tmp_path)).text == "# Second\n\nwords\n\n# First"


def test_epub_without_a_reading_order_is_reported(tmp_path):
    with pytest.raises(DataError, match="reading order"):
        extract(epub(tmp_path, spine=()))


def test_oversized_files_and_archives_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_module, "MAX_UNPACKED_BYTES", 100)
    with pytest.raises(DataError, match="expands"):
        extract(epub(tmp_path))
    monkeypatch.setattr(extract_module, "MAX_FILE_BYTES", 5)
    with pytest.raises(DataError, match="limit"):
        extract(write(tmp_path, "a.txt", "123456"))


def test_legacy_and_damaged_files_say_what_to_do(tmp_path):
    with pytest.raises(DataError, match=r"convert to \.docx"):
        extract(write(tmp_path, "a.DOC", "x"))
    with pytest.raises(DataError, match="could not be read"):
        extract(write(tmp_path, "a.epub", "not a zip"))


# --- chunking ---------------------------------------------------------------


def chunks(text, *, size=200, overlap=0, headings=True):
    found = chunk_text(text, source="d.md", max_chars=size, overlap=overlap, headings=headings)
    return [chunk.text for chunk in found]


def test_short_text_is_one_chunk_and_blank_text_none():
    assert chunks("# A\n\nhello\nworld") == ["# A\n\nhello\nworld"]
    assert chunks(" \n\n ") == []


@pytest.mark.parametrize("headings", [True, False])
@pytest.mark.parametrize(
    "text",
    [
        "word " * 500,
        "x" * 1500,
        "One sentence here. Another one there! " * 60,
        "\n".join(f"line {i} of the log" for i in range(200)),
        "# Top\n\n" + "\n\n".join(f"## Part {i}\n\nbody {i} text" for i in range(60)),
        "# " + "long heading " * 60 + "\n\nbody",
    ],
)
def test_no_chunk_is_too_long_and_no_word_is_lost(text, headings):
    found = chunks(text, overlap=60, headings=headings)
    assert max(map(len, found)) <= 200
    seen = " ".join(found)
    assert set(text.split()) - {"x" * 1500} <= set(seen.split())
    assert seen.count("x") >= text.count("x")


def test_long_text_keeps_its_order_without_overlap():
    text = " ".join(f"w{i}" for i in range(400))
    assert " ".join(chunks(text)).split() == text.split()


def test_neighbours_overlap():
    text = " ".join(f"Sentence number {i} ends here." for i in range(40))
    found = chunks(text, overlap=60)
    for before, after in pairwise(found):
        assert before.endswith(". ".join(after.split(". ")[:2]) + ".")
        assert not before.startswith(after[:20])


def test_later_chunks_of_a_section_name_the_section():
    body = " ".join(f"Step {i} is important." for i in range(30))
    found = chunks(f"# Mail\n\nintro\n\n## Restart\n\n{body}")
    assert found[0].startswith("# Mail")
    assert all(text.startswith("Mail > Restart\n\n") for text in found[2:])


def test_a_heading_is_not_left_at_the_end_of_a_chunk():
    filler = "a filler sentence of some length. " * 5
    found = chunks(f"{filler}\n\n## Next\n\n{'b' * 100}")
    assert not found[0].endswith("## Next")
    assert "## Next\n\nb" in found[1]


def test_comments_in_code_and_plain_text_are_not_headings():
    fenced = "# Real\n\n```\n# comment\n```\n\n" + "tail words " * 30
    assert all("Real" in text and "comment\n\ntail" not in text for text in chunks(fenced)[1:])
    conf = "# option one\nvalue\n" * 20
    assert not any(" > " in text for text in chunks(conf, headings=False))


def test_ids_are_stable_and_depend_on_the_source():
    def ids(source, text="alpha"):
        return [c.id for c in chunk_text(text, source=source, max_chars=200, overlap=0)]

    assert ids("a") == ids("a")
    assert len({*ids("a"), *ids("b"), *ids("a", "beta")}) == 3


def test_excessive_overlap_is_a_configuration_error():
    with pytest.raises(ConfigError, match="chunk_overlap"):
        chunks("x", size=200, overlap=150)
