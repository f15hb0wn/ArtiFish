"""Rendering, exposure rules, the page guard, the turn driver and the terminal."""

from __future__ import annotations

import asyncio
import html
import threading
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from artifish.chat import app as chat_app
from artifish.chat.app import chat_messages, rated_exchange, run_turn
from artifish.chat.cli import app as chat_cli
from artifish.chat.cli import open_backend
from artifish.chat.render import (
    answer_markdown,
    is_web_link,
    notices_html,
    plain_markdown,
    sources_html,
)
from artifish.chat.security import PageGuard, check_exposure, login_check
from artifish.chat.session import ChatSession, Exchange, Grounding, Turn
from artifish.chat.terminal import printable, repl
from artifish.config import ChatSettings, Settings, load_settings
from artifish.errors import ConfigError, EndpointError
from artifish.rag.retrieve import Passage

REPO = Path(__file__).parents[2]
GOOD_PASSWORD = "correct horse battery"


# --- rendering ----------------------------------------------------------------


def test_raw_html_in_an_answer_becomes_text():
    shown = answer_markdown('see <script>x()</script> <img src="http://e.vil/a">')
    assert "<" not in shown
    assert "&lt;script>" in shown


@pytest.mark.parametrize("image", ["![a](http://e.vil/?q=1)", "![a][ref]", "text ![](//e.vil)"])
def test_markdown_images_do_not_load(image):
    assert "![" not in answer_markdown(image)


def test_code_is_shown_unchanged():
    text = "Run:\n```html\n<b>![x](y)</b>\n```\nor `a < b` and <i>"
    assert answer_markdown(text) == "Run:\n```html\n<b>![x](y)</b>\n```\nor `a < b` and &lt;i>"


def test_unclosed_fence_runs_to_the_end_while_streaming():
    assert answer_markdown("```\n<b>") == "```\n<b>"


def test_shorter_or_other_fence_does_not_close_a_block():
    text = "````\n```\n<b>\n~~~~\n<i>\n````\n<u>"
    assert answer_markdown(text) == "````\n```\n<b>\n~~~~\n<i>\n````\n&lt;u>"


def test_diagrams_are_shown_as_source():
    assert answer_markdown("```Mermaid\ngraph TD\n```") == "```text\ngraph TD\n```"


def test_autolinks_still_work():
    assert answer_markdown("<https://example.org/a>") == "<https://example.org/a>"


@pytest.mark.parametrize(
    "typed",
    ["# title", "<13>sshd", "*x* _y_", "[a](http://b)", "![a](b)", "`c`", "- item", "1. item",
     "> quote", "    code", "a | b", "~~x~~", "&lt;", "===", "\\*"],
)  # fmt: skip
def test_a_typed_message_is_shown_as_typed(typed):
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
