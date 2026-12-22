"""The browser interface."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

from artifish.chat.backends import ChatBackend
from artifish.chat.feedback import FeedbackLog
from artifish.chat.render import (
    answer_html,
    notices_html,
    plain_markdown,
    question_html,
    sources_html,
)
from artifish.chat.security import PageGuard, check_exposure, login_check
from artifish.chat.session import (
    PRESETS,
    ChatSession,
    Event,
    Exchange,
    Grounding,
    Notice,
    Turn,
)
from artifish.config import Settings
from artifish.deps import require
from artifish.errors import ArtifishError, ConfigError
from artifish.redact import redact

log = logging.getLogger(__name__)

TICK_S = 0.5
# Below Gradio's 40 worker threads. Anyone beyond it waits without seeing why.
_CONCURRENT_ANSWERS = 32
_FONTS = ["system-ui", "Segoe UI", "Roboto", "sans-serif"]  # none fetched from the internet

_CSS = """
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
#af-header h1 { margin: 0; font-size: 1.4rem; }
#af-header p { margin: 0; }
/* Let wide code blocks scroll inside a message instead of widening the page. */
.main, .main .wrap, .contain, .contain .column, #af-columns { min-width: 0 !important;
  max-width: 100%; }
#af-chat { height: 62vh; min-height: 320px; }
#af-chat, #af-message { border: 1px solid var(--border-color-primary) !important; }
#af-chat .top-panel { display: none; }  /* "New conversation" does the same */
#af-status p { margin: 0 0 4px; font-size: 0.9rem; }
#af-status { padding: 0; min-height: 0; }
#af-message button { background: var(--button-primary-background-fill);
  color: var(--button-primary-text-color); border-radius: 8px; padding: 6px 14px; }
.af-muted { color: var(--body-text-color-subdued); }
.af-muted, .af-note { font-size: 0.9rem; }
.af-note { border-left: 3px solid var(--color-accent); padding-left: 8px; }
.af-error { border-left: 3px solid #dc2626; padding-left: 8px; }
.af-sources { padding-left: 1.4em; margin: 0; list-style: decimal; }
.af-sources li { margin-bottom: 8px; overflow-wrap: anywhere; }
.af-sources a { text-decoration: underline; padding: 0; margin: 0; }
.af-sources summary { cursor: pointer; font-size: 0.85rem; }
.af-sources blockquote { margin: 4px 0; font-size: 0.85rem; white-space: pre-wrap;
  max-height: 14em; overflow: auto; }
.af-message { white-space: normal; overflow-wrap: anywhere; }
.af-typed { white-space: pre-wrap; }
@media (max-width: 760px) {
  #af-columns { flex-direction: column; }
  #af-columns > .column { width: 100%; }
  .gradio-container, .main { width: 100vw; }
  .main { padding: 12px !important; }
  #af-chat { height: 58vh; }
}
"""

# Gradio copies a message by the HTML it was given, and also puts that HTML into
# the label a screen reader announces. Copying should give the text of the
# message, which data-source holds. The label only has to say who speaks: the
# text follows as the content. It is never made from the text, so setting it
# once settles it, whatever the message says.
_SCRIPT = """
(() => {
  // A message is copied as HTML that starts with a key. An answer can imitate the
  // HTML but not know a key. The key is looked up on the page and not fixed in this
  // script, because a restarted server uses another one while the page stays open.
  const wrapped = text => {
    const start = /^<div class="(af-[0-9a-f]{32}) /.exec(text);
    return start && document.querySelector(`#af-chat .af-message.${start[1]}`);
  };
  const plain = text => wrapped(text)
    ? new DOMParser().parseFromString(text, 'text/html').body.firstElementChild.dataset.source
    : text;
  const clipboard = navigator.clipboard;
  if (clipboard) {
    const write = clipboard.writeText.bind(clipboard);
    clipboard.writeText = text => write(plain(text));
  }
  // Without HTTPS there is no clipboard object, and Gradio copies from a text area.
  document.addEventListener('copy', event => {
    const text = event.target.value;
    if (typeof text !== 'string' || !wrapped(text)) return;
    event.clipboardData.setData('text/plain', plain(text));
    event.preventDefault();
  });
  new MutationObserver(() => {
    for (const speaker of ['user', 'bot']) {
      const label = `${speaker}'s message`;
      const wrong = `#af-chat [data-testid="${speaker}"]:not([aria-label="${label}"])`;
      for (const message of document.querySelectorAll(wrong)) {
        message.setAttribute('role', 'group');
        message.setAttribute('aria-label', label);
      }
    }
  }).observe(document, {
    subtree: true, childList: true, attributes: true, attributeFilter: ['aria-label'],
  });
})();
"""


def launch(settings: Settings, backend: ChatBackend, grounding: Grounding) -> Any:
    """Start serving and return the running Gradio app."""
    check_exposure(settings.chat)
    chat = settings.chat
    app = build_app(settings, backend, grounding)
    gr = require("gradio", extra="chat")
    from starlette.middleware import Middleware

    login = login_check(chat)
    try:
        app.launch(
            server_name=chat.host,
            server_port=chat.port,
            auth=login,
            share=False,
            quiet=True,
            prevent_thread_lock=True,
            footer_links=[],
            mcp_server=False,
            ssr_mode=False,
            pwa=False,
            run_history=False,
            enable_monitoring=False,
            max_file_size=1,  # nothing here accepts uploads
            app_kwargs={
                "middleware": [Middleware(PageGuard, local_only=login is None)],
                "openapi_url": None,
            },
            theme=_theme(gr),
            # Not css=: Gradio limits that to the inner page, and the overflow
            # rule has to reach the outer containers.
            head=f"<style>{_CSS}</style><script>{_SCRIPT}</script>",
        )
    except OSError as exc:
        raise ConfigError(
            f"cannot listen on {chat.host}:{chat.port} ({exc}); choose another chat.port"
        ) from exc
    return app


def _theme(gr: Any) -> Any:
    # The stock secondary text is too pale to read comfortably on white.
    return gr.themes.Soft(font=_FONTS, font_mono=["ui-monospace", "monospace"]).set(
        body_text_color_subdued="*neutral_600",
        body_text_color_subdued_dark="*neutral_300",
        block_info_text_color="*neutral_600",
        block_info_text_color_dark="*neutral_300",
    )


def build_app(settings: Settings, backend: ChatBackend, grounding: Grounding) -> Any:
    """Lay out the page. All conversation state lives in the per-user session."""
    gr = require("gradio", extra="chat")
    feedback = FeedbackLog(settings.chat.feedback_dir)

    def respond(
        text: str, instruction: str | None, documents: bool, web: bool, session: ChatSession | None
    ) -> Iterator[dict[Any, Any]]:
        session = session or ChatSession(backend, settings, grounding)
        if not text.strip():
            yield {state: session}
            return
        turn = session.ask(
            text,
            instruction=instruction or "",
            use_documents=documents,
            use_web=web and grounding.web_enabled,
        )
        yield {state: session, box: gr.Textbox(value="", submit_btn=False, stop_btn="Stop")}
        for status_text in run_turn(turn):
            yield {
                chatbot: chat_messages(session, working_on=turn.exchange),
                status: status_text,
                sources: sources_html(turn.exchange.sources),
            }
        cleared = all(e is not turn.exchange for e in session.exchanges)
        # Give the question back when it got no answer, to edit or retry.
        retry = text if not turn.exchange.answer and not cleared else ""
        yield {
            chatbot: chat_messages(session),
            box: gr.Textbox(value=retry, submit_btn="Send", stop_btn=False),
            **({status: ""} if cleared else {}),
        }

    def stop(session: ChatSession | None) -> None:
        if session is not None:
            session.stop()

    def clear(session: ChatSession | None) -> tuple[list[Any], str, str]:
        if session is not None:
            session.reset()
        return [], "", sources_html(())

    def rate(session: ChatSession | None, event: Any) -> str:
        exchange = rated_exchange(session, event.index)
        if exchange is None:
            return notices_html(["That answer is no longer available to rate."], kind="error")
        rating = {True: "up", False: "down"}.get(event.liked, "withdrawn")
        try:
            feedback.record(exchange, rating=rating, model=backend.name)
        except ArtifishError as exc:
            return notices_html([str(exc)], kind="error")
        return notices_html([f"Rating saved ({rating})."])

    # Gradio passes event data to parameters annotated with this exact class,
    # which cannot be named in the signature because gradio is optional.
    rate.__annotations__["event"] = gr.LikeData

    with gr.Blocks(title="ArtiFish chat", analytics_enabled=False) as app:
        state = gr.State(None)
        gr.Markdown(f"# ArtiFish\n\n{plain_markdown(backend.name)}", elem_id="af-header")
        with gr.Row(elem_id="af-columns"):
            with gr.Column(scale=3, min_width=320):
                chatbot = gr.Chatbot(
                    elem_id="af-chat",
                    label="Conversation",
                    show_label=False,
                    height=None,
                    # Messages arrive as HTML made by artifish.chat.render.
                    render_markdown=False,
                    sanitize_html=True,
                    allow_tags=False,
                    latex_delimiters=[],  # "$" is common in shell commands and logs
                    buttons=["copy"],
                    layout="bubble",
                    placeholder="Ask a question or paste a log message.",
                )
                status = gr.HTML(elem_id="af-status")
                box = gr.Textbox(
                    label="Message",
                    placeholder="Enter sends, Shift+Enter starts a new line",
                    lines=1,
                    max_lines=12,
                    autofocus=True,
                    submit_btn="Send",
                    stop_btn=False,
                    elem_id="af-message",
                )
                clear_button = gr.Button("New conversation", size="sm", variant="secondary")
            with gr.Column(scale=1, min_width=260):
                preset = gr.Dropdown(
                    choices=[("None", ""), *((p, p) for p in PRESETS)],
                    value="",
                    label="Instruction",
                    info="Placed before each message. Pick one or type your own.",
                    allow_custom_value=True,
                )
                documents = gr.Checkbox(
                    label="Search my documents",
                    value=settings.rag.data_dir is not None,
                    info="Uses the index built with artifish rag.",
                )
                web = gr.Checkbox(
                    label="Search the web",
                    interactive=grounding.web_enabled,
                    info=f"Sends your message to {settings.web.provider}."
                    if grounding.web_enabled
                    else "Off. Set web.provider to enable it.",
                )
                gr.Markdown("### Sources")
                sources = gr.HTML(sources_html(()), elem_id="af-sources")
                gr.HTML(
                    '<p class="af-muted">Rating an answer saves it with your question '
                    "on this server.</p>"
                )

        box.submit(
            respond,
            [box, preset, documents, web, state],
            [state, chatbot, status, sources, box],
            show_progress="hidden",
            concurrency_limit=_CONCURRENT_ANSWERS,
            api_visibility="private",
        )
        quick = {"show_progress": "hidden", "queue": False, "api_visibility": "private"}
        box.stop(stop, [state], None, **quick)
        # The bin icon on the conversation empties only the display by itself.
        for trigger in (clear_button.click, chatbot.clear):
            trigger(clear, [state], [chatbot, status, sources], **quick)
        chatbot.like(rate, [state], [status], **quick)
    return app


def run_turn(turn: Turn) -> Iterator[str]:
    """Drive ``turn`` and yield the status line whenever the page should be redrawn.

    The turn runs in its own thread so this generator is never stuck waiting
    for the model: Stop, a new conversation and a closed browser tab all take
    effect within one tick, and a slow model can be seen to be working.
    """
    events: queue.SimpleQueue[Event | BaseException | None] = queue.SimpleQueue()

    def work() -> None:
        try:
            for event in turn:
                events.put(event)
            events.put(None)
        except BaseException as exc:
            events.put(exc)

    started = time.monotonic()
    notices: list[str] = []
    threading.Thread(target=work, name="artifish-answer", daemon=True).start()
    try:
        yield status_html(notices, waited_s=0)
        while not turn.stopped:
            batch = _next_batch(events)
            notices += [event.text for event in batch if isinstance(event, Notice)]
            last = batch[-1] if batch else ""
            if last is None:
                yield status_html(notices)
                return
            if isinstance(last, BaseException):
                yield status_html(notices, error=_explain(last))
                return
            waiting = not turn.exchange.answer
            yield status_html(notices, waited_s=time.monotonic() - started if waiting else None)
        yield status_html([*notices, "Stopped."])
    finally:
        turn.stop()


def _next_batch(
    events: queue.SimpleQueue[Event | BaseException | None],
) -> list[Event | BaseException | None]:
    """Everything that is ready, so a fast model does not cause a redraw per token."""
    batch: list[Event | BaseException | None] = []
    with contextlib.suppress(queue.Empty):
        batch.append(events.get(timeout=TICK_S))
        while True:
            batch.append(events.get_nowait())
    return batch


def _explain(error: BaseException) -> str:
    if isinstance(error, ArtifishError):
        return redact(str(error))
    log.error("answering failed with %s", type(error).__name__)
    log.debug("answer failure", exc_info=error)
    return f"Unexpected {type(error).__name__}; run with artifish --verbose for details."


def status_html(
    notices: Sequence[str], *, waited_s: float | None = None, error: str | None = None
) -> str:
    parts = [notices_html(notices)]
    if error is not None:
        parts.append(notices_html([error], kind="error"))
    if waited_s is not None:
        # Outside the live region: a screen reader should not read a counter.
        parts.append(f'<p class="af-muted" aria-hidden="true">Working ... {waited_s:.0f} s</p>')
    return "".join(parts)


def chat_messages(
    session: ChatSession, *, working_on: Exchange | None = None
) -> list[dict[str, str]]:
    """Two messages per exchange, always, so a rated message maps back to its exchange."""
    messages = []
    for exchange in session.exchanges:
        pending = "..." if exchange is working_on else "(no answer)"
        answer = answer_html(exchange.answer) if exchange.answer else pending
        messages += [
            {"role": "user", "content": question_html(exchange.question)},
            {"role": "assistant", "content": answer},
        ]
    return messages


def rated_exchange(session: ChatSession | None, index: Any) -> Exchange | None:
    """The exchange behind a rated message. ``index`` comes from the browser."""
    if session is None or not isinstance(index, int) or index < 0 or index % 2 == 0:
        return None
    position = index // 2
    if position >= len(session.exchanges) or not session.exchanges[position].answer:
        return None
    return session.exchanges[position]
