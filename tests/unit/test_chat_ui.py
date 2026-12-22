"""Rendering, exposure rules, the page guard, the turn driver and the terminal."""

from __future__ import annotations

import asyncio
import html
import inspect
import random
import threading
import time
from html.parser import HTMLParser
from pathlib import Path

import pytest
from typer.testing import CliRunner

from artifish.chat import app as chat_app
from artifish.chat.app import chat_messages, rated_exchange, run_turn
from artifish.chat.cli import app as chat_cli
from artifish.chat.cli import open_backend
from artifish.chat.render import (
    MESSAGE_START,
    answer_html,
    is_web_link,
    notices_html,
    plain_markdown,
    question_html,
    sources_html,
)
from artifish.chat.security import PageGuard, check_exposure, login_check
from artifish.chat.session import ChatSession, Exchange, Grounding, Turn
from artifish.chat.terminal import printable, repl
from artifish.config import ChatSettings, Settings, load_settings
from artifish.errors import ConfigError, EndpointError
from artifish.rag.retrieve import Passage
from fakes.hostile import HOSTILE_MARKDOWN

REPO = Path(__file__).parents[2]
GOOD_PASSWORD = "correct horse battery"


# --- rendering ----------------------------------------------------------------


class Elements(HTMLParser):
    """What a browser would build from the HTML of a message."""

    def __init__(self, markup: str) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text = ""
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text += data

    def handle_comment(self, data):
        raise AssertionError(f"a comment: {data}")

    handle_decl = handle_pi = unknown_decl = handle_comment

    def named(self, name):
        return [attrs for tag, attrs in self.tags if tag == name]


KEY = MESSAGE_START.split('"')[1]

#: Every attribute that a message may have. Values are checked separately.
ATTRIBUTES = {
    "div": {"class", "data-source"}, "a": {"href", "title", "target", "rel"},
    "ol": {"start"}, "th": {"style"}, "td": {"style"},
    "button": {"type", "class", "title", "aria-label"}, "span": {"class"}, "path": {"d"},
    "svg": {"viewbox", "width", "height", "fill", "stroke", "aria-hidden"},
    **{tag: set() for tag in ("p", "br", "hr", "em", "strong", "s", "code", "pre", "ul", "li",
                              "blockquote", "table", "thead", "tbody", "tr", "h1", "h2")},
}  # fmt: skip


def assert_inert(markup: str) -> Elements:
    page = Elements(markup)
    for tag, attrs in page.tags:
        assert set(attrs) <= ATTRIBUTES[tag], (tag, attrs)
        assert attrs.get("style", "text-align:left")[:11] == "text-align:", attrs
        assert "href" not in attrs or is_web_link(attrs["href"]), attrs
        assert tag not in {"div", "span", "button"} or attrs.get("class") in {
            f"{KEY} af-message prose", "code_wrap", "copy-text", "check", "copy_code_button"
        }  # fmt: skip
    return page


def test_raw_html_in_an_answer_becomes_text():
    page = assert_inert(answer_html('see <script>x()</script> <img src="http://e.vil/a">'))
    assert page.text == 'see <script>x()</script> <img src="http://e.vil/a">\n'


@pytest.mark.parametrize("text", HOSTILE_MARKDOWN)
def test_no_part_of_an_answer_becomes_an_element(text):
    page = assert_inert(answer_html(text))
    assert "<" in page.text, "shown, not dropped"


def test_no_combination_of_markup_becomes_an_element():
    pieces = [
        "`", "``", "```", "~~~", "\\", "\n", "\n\n", "    ", "\t", "- ", "> ", "1. ", "|",
        "|-|-|\n",
        "<b style=position:fixed>", "</code></pre>", "<!--", "-->", "<![CDATA[", "<?x", "<script>",
        "![a](http://e.vil/)", "[a](", "<http://e.vil/", ">", '"', "'", ")", "&lt;b&gt;", "&#60;i>",
        "[r]: http://e.vil/ '", "[r]", "http://e.vil/\"onclick=x", "*", "_", "~~", "#", "mermaid\n",
        "\0", "\r", "\u2028", "text",
    ]  # fmt: skip
    choose = random.Random(0)
    for _ in range(3000):
        assert_inert(answer_html("".join(choose.choices(pieces, k=choose.randint(2, 14)))))


@pytest.mark.parametrize("image", ["![a](http://e.vil/?q=1)", "![a][r]\n\n[r]: http://e.vil/?q=1"])
def test_markdown_images_become_links(image):
    page = assert_inert(answer_html(image))
    assert [link["href"] for link in page.named("a")] == ["http://e.vil/?q=1"]


@pytest.mark.parametrize("url", ["javascript:x()", "data:text/html,x", "//e.vil", "/logout"])
def test_only_web_links_are_clickable(url):
    page = assert_inert(answer_html(f"[a]({url})"))
    assert page.text == f"[a]({url})\n"


def test_markdown_keeps_its_structure():
    text = "# T\n\n1. *a*\n2. **b**\n\n| x | y |\n|:-:|---|\n| `<i>` | ~~2~~ |\n\none\ntwo"
    tags = [tag for tag, _ in assert_inert(answer_html(text)).tags]
    for tag in ("h1", "ol", "em", "strong", "table", "th", "code", "s", "br"):
        assert tag in tags


@pytest.mark.parametrize(
    "text",
    ["```html\n{}```", "~~~~\n{}~~~~", "```mermaid\n{}", "```{{.x #y}}\n{}```\n", "````\n{}````"],
)
def test_code_is_shown_unchanged(text):
    code = "\tif (a<b && c>d)\n    <b>![x](y)</b>\n\n  \\` ``x``\n"
    markup = answer_html(text.format(code))
    page = assert_inert(markup)
    assert page.text.strip("\n") == code.strip("\n")
    assert len(page.named("pre")) == 1
    assert inspect.cleandoc(markup) == markup, "Gradio does this to every message"


def test_web_addresses_in_prose_are_clickable():
    text = (
        "See https://e.org/a_b_c?x=1&y=2, (http://e.org/b) and https://e.org/w/C_(x). "
        "**https://e.org/d** `https://e.org/code` [https://e.org/e](https://e.org/f)"
    )
    page = assert_inert(answer_html(text))
    assert [link["href"] for link in page.named("a")] == [
        "https://e.org/a_b_c?x=1&y=2", "http://e.org/b", "https://e.org/w/C_(x)",
        "https://e.org/d", "https://e.org/f",
    ]  # fmt: skip
    assert page.text.startswith("See https://e.org/a_b_c?x=1&y=2, (http://e.org/b) and")


def test_look_alike_names_are_not_prettified():
    page = assert_inert(answer_html("<https://xn--pypl-2ve.com/>"))
    assert page.text == "https://xn--pypl-2ve.com/\n"


@pytest.mark.parametrize("make", [answer_html, question_html])
def test_a_message_carries_its_own_text_for_copying(make):
    text = 'a "b" <c>\n\t&lt; `d`'
    markup = make(text)
    assert markup.startswith(MESSAGE_START)
    assert Elements(markup).tags[0][1]["data-source"] == text


@pytest.mark.parametrize("typed", ["  # title\n\n\t*x* <b>`c`</b> &lt; http://a\r\n", "<13>sshd"])
def test_a_typed_message_is_shown_as_typed(typed):
    page = Elements(question_html(typed))
    assert page.text == typed
    assert len(page.tags) == 1


@pytest.mark.parametrize(
    "typed",
    ["# title", "<13>sshd", "*x* _y_", "[a](http://b)", "![a](b)", "`c`", "- item", "1. item",
     "> quote", "    code", "a | b", "~~x~~", "&lt;", "===", "\\*"],
)  # fmt: skip
def test_a_name_is_escaped_for_markdown(typed):
    shown = plain_markdown(typed)
    assert shown != typed
    assert html.unescape(shown).replace("\xa0", " ") == typed


def test_ordinary_prose_is_not_escaped():
    assert plain_markdown("Is 10.0.0.1 up? It's well-known (I think).") == (
        "Is 10.0.0.1 up? It's well-known (I think)."
    )


@pytest.mark.parametrize(
    ("source", "linked"),
    [
        ("https://example.org/a?b=1", True),
        ("http://example.org", True),
        ("javascript:alert(1)", False),
        ("java\nscript:alert(1)", False),
        ("data:text/html,x", False),
        ("file:///etc/passwd", False),
        ("/docs/plan.pdf", False),
        ("https://", False),
        ("http://[bad", False),
    ],
)
def test_only_web_sources_become_links(source, linked):
    assert is_web_link(source) is linked
    rendered = sources_html([Passage(text="t", source=source, score=1.0, chunk_id="1")])
    assert ("<a " in rendered) is linked


def test_sources_and_notices_are_escaped():
    passage = Passage(
        text="<script>x</script>", source='https://e.org/"onclick="x', score=1.0, chunk_id="1"
    )
    rendered = sources_html([passage]) + notices_html(["<img src=x>"])
    assert "<script" not in rendered and "<img" not in rendered and '"onclick' not in rendered


# --- who can reach the page ---------------------------------------------------


@pytest.mark.parametrize(
    "chat",
    [
        {"host": "0.0.0.0"},
        {"host": "192.168.1.5", "username": "ana"},
        {"host": "::", "password": GOOD_PASSWORD},
        {"host": "0.0.0.0", "username": "ana", "password": "changme"},
        {"host": "0.0.0.0", "username": "ana", "password": "Password12345!"},
        {"host": "0.0.0.0", "username": "ana", "password": "short"},
        {"username": "administrator", "password": "Administrator"},
        {"username": "someone-long", "password": "Someone-Long"},
        {"username": "ana"},
        {"host": "0.0.0.0", "username": "ana", "password": " " * 14},
    ],
)
def test_unsafe_exposure_is_refused(chat):
    with pytest.raises(ConfigError) as caught:
        check_exposure(ChatSettings(**chat))
    assert chat.get("password", "\0") not in str(caught.value)


@pytest.mark.parametrize(
    "chat", [{}, {"host": "0.0.0.0", "username": "ana", "password": GOOD_PASSWORD}]
)
def test_safe_exposure_is_accepted(chat):
    check_exposure(ChatSettings(**chat))


def test_login_needs_both_parts_right():
    allowed = login_check(ChatSettings(username="ana", password=GOOD_PASSWORD))
    assert allowed("ana", GOOD_PASSWORD)
    assert not allowed("ana", "x") and not allowed("bob", GOOD_PASSWORD)
    assert not allowed("än", "ü"), "non-ASCII input must not crash the login"
    assert login_check(ChatSettings()) is None


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_credentials_do_not_lock_everyone_out(blank):
    chat = ChatSettings(username=blank, password=blank)
    check_exposure(chat)
    assert login_check(chat) is None


def request(host: str, *, local_only: bool, origin: str | None = None) -> dict:
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = []

    async def send(message):
        sent.append(message)

    headers = [(b"host", host.encode())] + ([(b"origin", origin.encode())] if origin else [])
    scope = {"type": "http", "headers": headers}
    asyncio.run(PageGuard(inner, local_only=local_only)(scope, None, send))
    return {"status": sent[0]["status"], "headers": dict(sent[0]["headers"])}


@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("localhost:7860", 200),
        ("127.0.0.1:7860", 200),
        ("[::1]:7860", 200),
        ("attacker.example:7860", 421),
        ("127.0.0.1.attacker.example", 421),
        ("", 421),
        ("[bad", 421),
    ],
)
def test_a_page_without_login_only_answers_to_local_names(host, status):
    assert request(host, local_only=True)["status"] == status


@pytest.mark.parametrize(
    ("origin", "status"),
    [("http://localhost:7860", 200), ("https://attacker.example", 421), ("null", 421)],
)
def test_other_web_sites_cannot_send_requests_to_a_page_without_login(origin, status):
    assert request("127.0.0.1:7860", local_only=True, origin=origin)["status"] == status


def test_responses_carry_the_content_policy():
    reply = request("chat.example.org", local_only=False)
    assert reply["status"] == 200
    policy = reply["headers"][b"content-security-policy"].decode()
    assert "img-src 'self' data: blob:" in policy and "connect-src 'self'" in policy


# --- driving a turn -----------------------------------------------------------


def make_turn(events, answer="") -> Turn:
    turn = Turn(Exchange("q", answer))
    turn.events = events
    return turn


def test_error_ends_the_turn_with_an_escaped_message():
    def events():
        raise EndpointError("no <b>server</b>")
        yield

    last = list(run_turn(make_turn(events())))[-1]
    assert "no &lt;b&gt;server" in last and "Working" not in last


def test_unexpected_error_does_not_leak_details():
    def events():
        raise RuntimeError("prompt text")
        yield

    last = list(run_turn(make_turn(events())))[-1]
    assert "RuntimeError" in last and "prompt text" not in last


def test_stop_takes_effect_while_the_model_is_silent(monkeypatch):
    monkeypatch.setattr(chat_app, "TICK_S", 0.02)
    release = threading.Event()

    def events():
        release.wait(10)
        yield from ()

    turn = make_turn(events())
    views = run_turn(turn)
    assert "Working" in next(views)
    assert "Working" in next(views), "the page is refreshed although nothing arrived"
    turn.stop()
    started = time.monotonic()
    assert "Stopped." in list(views)[-1]
    assert time.monotonic() - started < 2
    release.set()


def test_closing_the_page_stops_the_turn():
    turn = make_turn(iter(()))
    views = run_turn(turn)
    next(views)
    views.close()
    assert turn.stopped


def test_rated_message_maps_to_its_exchange():
    chat = ChatSession(None, Settings(), Grounding(Settings()))
    chat.exchanges = [Exchange("q1"), Exchange("q2", "a2")]
    assert len(chat_messages(chat)) == 4
    assert rated_exchange(chat, 3) is chat.exchanges[1]
    for index in (0, 1, 2, 5, -1, "3", None, [1, 0]):
        assert rated_exchange(chat, index) is None
    assert rated_exchange(None, 1) is None


# --- terminal and command line --------------------------------------------------


def test_terminal_strips_escape_sequences():
    assert printable("a\x1b]0;title\x07b\x9b31m\r\tc\n") == "a]0;titleb31m\tc\n"


def run_terminal(monkeypatch, capsys, server, *lines, settings=None):
    settings = settings or Settings.model_validate({"endpoint": {"base_url": server.base_url}})
    feed = iter(lines)

    def fake_input(_prompt=""):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    chat = ChatSession(open_backend(settings, False, None, None), settings, Grounding(settings))
    repl(chat, interactive=False)
    return chat, capsys.readouterr()


def test_terminal_answers_on_stdout_and_notes_on_stderr(monkeypatch, capsys, server):
    server.reply = {"content": "Hello.", "finish_reason": "length"}
    chat, captured = run_terminal(monkeypatch, capsys, server, "hi", "/reset", "", "/web", "/what")
    assert captured.out == "Hello.\n"
    assert "incomplete" in captured.err
    assert "web.provider" in captured.err and "Unknown command /what" in captured.err
    assert chat.exchanges == []


def test_terminal_survives_a_server_error(monkeypatch, capsys, server):
    server.failures = [(400, {"error": {"message": "bad idea"}})]
    server.reply = "fine"
    _, captured = run_terminal(monkeypatch, capsys, server, "one", "two", "/quit", "three")
    assert "error:" in captured.err and "bad idea" in captured.err
    assert captured.out == "fine\n"
    assert len(server.bodies()) == 2


def test_adapter_without_local_is_explained(tmp_path):
    with pytest.raises(ConfigError, match="--local"):
        open_backend(Settings(), False, tmp_path, None)


def test_model_option_does_not_change_the_shared_settings(server):
    settings = Settings.model_validate({"endpoint": {"base_url": server.base_url}})
    assert open_backend(settings, False, None, "my-adapter").name == "my-adapter"
    assert settings.endpoint.model is None


def test_web_refuses_open_binding_before_loading_anything(monkeypatch):
    monkeypatch.setenv("ARTIFISH_CHAT__HOST", "0.0.0.0")
    result = CliRunner().invoke(chat_cli, ["web", "--local"])
    assert isinstance(result.exception, ConfigError)
    assert "chat.password" in str(result.exception)


# --- the example settings -------------------------------------------------------


def test_example_settings_load_and_match_the_defaults():
    assert load_settings(REPO / "settings.example.yaml", env={}) == Settings()


def test_example_settings_document_every_field():
    text = (REPO / "settings.example.yaml").read_text()
    blocks: dict[str, str] = {}
    section = ""
    for line in text.splitlines():
        bare = line.removeprefix("# ")
        if bare[:1].isalpha() and bare.endswith(":") and " " not in bare:
            section = bare[:-1]
        blocks[section] = blocks.get(section, "") + bare.strip().removeprefix("# ") + "\n"
    for name, info in Settings.model_fields.items():
        model = info.default_factory or type(info.default)
        fields = getattr(model, "model_fields", None)
        if name == "judge":
            fields = Settings.model_fields["endpoint"].default_factory.model_fields
        assert name in blocks, f"section {name} is not documented"
        for field in fields:
            assert f"\n{field}:" in blocks[name], f"{name}.{field} is not documented"


def test_an_empty_model_name_with_local_means_the_configured_one(monkeypatch):
    loaded = []
    monkeypatch.setattr(
        "artifish.chat.cli.LocalBackend.load",
        lambda settings, adapter: loaded.append(settings.model.id),
    )
    open_backend(Settings(), True, None, "")
    assert loaded == [Settings().model.id]
