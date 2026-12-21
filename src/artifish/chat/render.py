"""Turn untrusted text into something safe to display in a browser.

Questions, answers and retrieved passages can all carry text written by an
attacker: that is what a log line is. The browser must show it, not run it.
Escaping here is the first layer; the page's content security policy (see
:mod:`artifish.chat.security`) is the second and does not depend on this
module agreeing with the browser about how Markdown is parsed.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from artifish.rag.retrieve import Passage

_EXCERPT_CHARS = 600
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$")
_CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)", re.DOTALL)
_INLINE_MARKUP = re.compile(r"[\\`*_\[\]|~<&]")
_BLOCK_MARKUP = re.compile(r"^([#>+=-]|\d+(?=[.)]))", re.MULTILINE)
_INDENT = re.compile(r"^[ \t]+", re.MULTILINE)
_RAW_HTML = re.compile(r"<(?!https?://[^\s<>]+>)")  # <https://...> is Markdown for a link
_CONTROL = re.compile(r"[\x00-\x20\x7f-\x9f]")


def answer_markdown(text: str) -> str:
    """Keep the Markdown of an answer but neutralise raw HTML and images.

    Images are turned into links: a browser fetches an image without asking,
    which lets a prompt injection send the conversation to someone else's
    server through the image address.
    """
    return _outside_fences(text, _neutralise)


def plain_markdown(text: str) -> str:
    """Escape ``text`` completely, so a pasted log line looks as it was typed.

    Only characters that would act as markup are escaped, because screen
    readers are given this text as it is.
    """
    text = _INLINE_MARKUP.sub(_entity, text)
    text = _INDENT.sub(lambda m: "&nbsp;" * len(m.group().expandtabs(4)), text)
    return _BLOCK_MARKUP.sub(_block_entity, text)


def _entity(match: re.Match[str]) -> str:
    return f"&#{ord(match.group())};"


def _block_entity(match: re.Match[str]) -> str:
    # A number that starts a line would begin a list; escaping its first digit is enough.
    first, rest = match.group()[0], match.group()[1:]
    return f"&#{ord(first)};{rest}"


def notices_html(notices: Iterable[str], *, kind: str = "note") -> str:
    items = "".join(f'<p class="af-{kind}">{html.escape(text)}</p>' for text in notices)
    return f'<div role="status">{items}</div>' if items else ""


def sources_html(passages: Sequence[Passage]) -> str:
    """A numbered list of passages, linked only when the source is a web page."""
    if not passages:
        return '<p class="af-muted">Sources for the latest answer appear here.</p>'
    return f'<ol class="af-sources">{"".join(map(_source_item, passages))}</ol>'


def is_web_link(source: str) -> bool:
    if _CONTROL.search(source):
        return False
    try:
        parts = urlsplit(source)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def _source_item(passage: Passage) -> str:
    label = html.escape(passage.source)
    if is_web_link(passage.source):
        label = f'<a href="{label}" target="_blank" rel="noopener noreferrer nofollow">{label}</a>'
    excerpt = passage.text.strip()
    if len(excerpt) > _EXCERPT_CHARS:
        excerpt = f"{excerpt[:_EXCERPT_CHARS].rstrip()} ..."
    return (
        f"<li>{label}<details><summary>Show excerpt</summary>"
        f"<blockquote>{html.escape(excerpt)}</blockquote></details></li>"
    )


def _outside_fences(text: str, change: Callable[[str], str]) -> str:
    """Apply ``change`` to everything except fenced code blocks.

    A fence that has not been closed yet, as happens while an answer streams,
    runs to the end of the text.
    """
    out: list[str] = []
    prose: list[str] = []
    fence = ""

    def flush() -> None:
        if prose:
            out.append(change("\n".join(prose)))
            prose.clear()

    for line in text.split("\n"):
        match = _FENCE.match(line)
        if fence:
            out.append(line)
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = ""
        elif match and not (match[1][0] == "`" and "`" in match[2]):
            flush()
            fence = match[1]
            # The page would draw a Mermaid diagram, and diagrams can hold
            # links and images; showing the source avoids that.
            out.append(re.sub("mermaid", "text", line, flags=re.IGNORECASE))
        else:
            prose.append(line)
    flush()
    return "\n".join(out)


def _neutralise(prose: str) -> str:
    out: list[str] = []
    end = 0
    for span in _CODE_SPAN.finditer(prose):
        out += [_neutralise_text(prose[end : span.start()]), span.group()]
        end = span.end()
    out.append(_neutralise_text(prose[end:]))
    return "".join(out)


def _neutralise_text(text: str) -> str:
    return _RAW_HTML.sub("&lt;", text).replace("![", "&#33;[")
