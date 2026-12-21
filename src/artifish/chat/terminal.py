"""The terminal front end: answers on stdout, everything else on stderr."""

from __future__ import annotations

import contextlib
import re

import typer

from artifish.chat.session import ChatSession, Delta, Notice, Sources
from artifish.errors import ArtifishError
from artifish.redact import redact

HELP = """\
/docs   switch document search on or off
/web    switch web search on or off
/reset  start a new conversation
/quit   leave (also Ctrl+D)
Ctrl+C stops an answer."""

_COMMAND = re.compile(r"/[a-z]+")
# An answer can repeat escape sequences from a log and so retitle the window,
# recolour the screen or write to the clipboard.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    return _CONTROL.sub("", text)


def repl(session: ChatSession, *, interactive: bool) -> None:
    """Read messages until /quit or the end of input."""
    if interactive:
        with contextlib.suppress(ImportError):
            import readline  # noqa: F401  (gives input() line editing and history)
    use_documents = use_web = False
    while True:
        try:
            line = input("> " if interactive else "").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo(err=True)
            return
        if not line:
            continue
        if not _COMMAND.fullmatch(line):
            answer(session, line, use_documents=use_documents, use_web=use_web)
        elif line in {"/quit", "/exit"}:
            return
        elif line == "/reset":
            session.reset()
            _note("New conversation.")
        elif line == "/docs":
            use_documents = not use_documents
            _note(f"Document search is {'on' if use_documents else 'off'}.")
        elif line == "/web":
            if session.grounding.web_enabled:
                use_web = not use_web
                _note(f"Web search is {'on' if use_web else 'off'}.")
            else:
                _note("Web search needs web.provider in the settings.")
        else:
            _note(HELP if line == "/help" else f"Unknown command {line}.\n{HELP}")


def answer(session: ChatSession, text: str, *, use_documents: bool, use_web: bool) -> None:
    """Print one answer as it arrives. Problems are reported and do not end the chat."""
    turn = session.ask(text, use_documents=use_documents, use_web=use_web)
    mid_line = False

    def note(message: str) -> None:
        nonlocal mid_line
        if mid_line:
            typer.echo()
            mid_line = False
        _note(message)

    try:
        for event in turn:
            if isinstance(event, Delta) and event.text:
                typer.echo(printable(event.text), nl=False)
                mid_line = True
            elif isinstance(event, Notice):
                note(event.text)
            elif isinstance(event, Sources):
                for number, passage in enumerate(event.passages, start=1):
                    note(f"[{number}] {passage.source}")
    except KeyboardInterrupt:
        turn.stop()
        note("Stopped.")
    except ArtifishError as exc:
        note(f"error: {redact(str(exc))}")
    if mid_line:
        typer.echo()


def _note(message: str) -> None:
    typer.echo(printable(message), err=True)
