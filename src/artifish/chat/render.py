"""Turn untrusted text into something safe to display in a browser.

Questions, answers and retrieved passages can all carry text written by an
attacker: that is what a log line is. The browser must show it, not run it.

Markdown is therefore turned into HTML here and not in the browser. Escaping
the source and leaving the parsing to the page would only hold while both
agree on what is code and what is markup, and they differ in the corners. In
the HTML made here every tag is written by the renderer, and every "<" of the
text is an entity, so no later parser can find a tag in it. The page's
sanitiser and its content security policy (see :mod:`artifish.chat.security`)
are further layers.
"""

from __future__ import annotations

import html
import re
import secrets
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from markdown_it.renderer import RendererHTML
from markdown_it.rules_core import StateCore
from markdown_it.token import Token
from markdown_it.utils import EnvType, OptionsDict

if TYPE_CHECKING:
    from artifish.rag.retrieve import Passage

_EXCERPT_CHARS = 600
_INLINE_MARKUP = re.compile(r"[\\`*_\[\]|~<&]")
_BLOCK_MARKUP = re.compile(r"^([#>+=-]|\d+(?=[.)]))", re.MULTILINE)
_INDENT = re.compile(r"^[ \t]+", re.MULTILINE)
_CONTROL = re.compile(r"[\x00-\x20\x7f-\x9f]")
_ADDRESS = re.compile(r"\bhttps?://[^\s<>\"'`\\]+")

#: How every message starts. The script of the page looks for it, to copy
#: ``data-source`` instead of the HTML. The random part keeps text that merely
#: looks like a message from being taken for one.
MESSAGE_START = f'<div class="af-{secrets.token_hex(16)}'

# The class names make the page's own copy handler and its styles apply. It
# copies the text next to the button, so the button must contain none.
_COPY_BUTTON = (
    '<button type="button" class="copy_code_button" title="Copy code" aria-label="Copy code">'
    '<span class="copy-text"><svg viewBox="0 0 16 16" width="15" height="15" fill="none" '
    'stroke="currentColor" aria-hidden="true"><path d="M5.5 5.5h8v8h-8zM3.5 10.5h-1v-8h8v1"/>'
    '</svg></span><span class="check"><svg viewBox="0 0 16 16" width="15" height="15" '
    'fill="none" stroke="currentColor" aria-hidden="true"><path d="M3 8l3.5 3.5L13 5"/></svg>'
    "</span></button>"
)


def answer_html(text: str) -> str:
    """The Markdown of an answer as HTML, with HTML in the answer shown as text.

    Images become links: a browser fetches an image without asking, which lets
    a prompt injection send the conversation to someone else's server through
    the image address. Diagrams are shown as their source for the same reason.
    """
    return _message("prose", _MARKDOWN.render(text), source=text)


def question_html(text: str) -> str:
    """A message exactly as it was typed or pasted."""
    return _message("af-typed", html.escape(text), source=text)


def _message(kind: str, body: str, *, source: str) -> str:
    start = f'{MESSAGE_START} af-message {kind}" data-source="{html.escape(source)}">'
    message = f"{start}{body}</div>"
    # Gradio re-indents multi-line text, which would damage code.
    return message.replace("\n", "&#10;").replace("\t", "&#9;").replace("\r", "&#13;")


class _Renderer(RendererHTML):
    def link_open(
        self, tokens: Sequence[Token], idx: int, options: OptionsDict, env: EnvType
    ) -> str:
        if not tokens[idx].attrs.get("href"):
            return "<a>"  # "[text]()"; an empty address would lead back to this page
        tokens[idx].attrSet("target", "_blank")
        tokens[idx].attrSet("rel", "noopener noreferrer nofollow")
        return self.renderToken(tokens, idx, options, env)

    def code_block(
        self, tokens: Sequence[Token], idx: int, options: OptionsDict, env: EnvType
    ) -> str:
        code = html.escape(tokens[idx].content)
        return f'<div class="code_wrap">{_COPY_BUTTON}<pre><code>{code}</code></pre></div>\n'

    # No class for the language: the page would take it as a request to draw.
    fence = code_block


class _Markdown(MarkdownIt):
    def __init__(self) -> None:
        super().__init__("commonmark", {"html": False, "breaks": True}, renderer_cls=_Renderer)
        self.enable(["table", "strikethrough"])
        self.disable(["html_block", "html_inline", "image"])
        self.core.ruler.push("bare_addresses", _link_addresses)

    def validateLink(self, url: str) -> bool:
        return is_web_link(url)

    def normalizeLinkText(self, link: str) -> str:
        return link  # as written: decoding would show a look-alike name as the real one


def _link_addresses(state: StateCore) -> None:
    """Make web addresses in ordinary text clickable."""
    for block in state.tokens:
        inside_link = 0
        tokens: list[Token] = []
        for token in block.children or ():
            inside_link += {"link_open": 1, "link_close": -1}.get(token.type, 0)
            if token.type == "text" and not inside_link:
                tokens += _split_addresses(state.md, token)
            else:
                tokens.append(token)
        if block.children:
            block.children = tokens


def _split_addresses(md: MarkdownIt, token: Token) -> Iterable[Token]:
    end = 0
    for match in _ADDRESS.finditer(token.content):
        address = match.group().rstrip(".,;:!?*_~|]}")
        if address.endswith(")") and "(" not in address:
            address = address.rstrip(").,;:!?")
        target = md.normalizeLink(address)
        if not md.validateLink(target):
            continue
        yield Token("text", "", 0, content=token.content[end : match.start()])
        yield Token("link_open", "a", 1, attrs={"href": target})
        yield Token("text", "", 0, content=address)
        yield Token("link_close", "a", -1)
        end = match.start() + len(address)
    yield Token("text", "", 0, content=token.content[end:])


_MARKDOWN = _Markdown()


def plain_markdown(text: str) -> str:
    """Escape ``text`` for a place that expects Markdown."""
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
