"""One person's conversation, independent of any user interface.

The browser and terminal front ends both drive :class:`ChatSession` and differ
only in how they display the events it yields.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from artifish.chat.backends import AnswerStream, ChatBackend
from artifish.chat.history import ContextOverflowError, FittedPrompt, fit_history
from artifish.config import Settings
from artifish.errors import ArtifishError, ConfigError
from artifish.reasoning import split_reasoning

if TYPE_CHECKING:
    from artifish.rag.retrieve import Passage, Retriever

log = logging.getLogger(__name__)

#: Instructions offered as presets. They are placed before the input exactly as
#: ``artifish.data`` places them in training examples, so tuned models see the
#: shape they were tuned on.
PRESETS: tuple[str, ...] = (
    "Answer this question",
    "Identify this syslog message",
    "Explain this syslog message",
    "Create a JSON artifact from the message",
    "Explain this code",
)

Search = Callable[[str], "list[Passage]"]

# A template that opens <think> in the prompt, behind a server without a
# reasoning parser, streams the trace as if it were the answer and then a lone
# closing tag. An answer that merely mentions the tag has text after it.
_LEAKED_TRACE = re.compile(r"</think>\s*(\n|$)")


@dataclass(frozen=True, slots=True)
class Notice:
    """Something the person should know about how the answer was produced."""

    text: str


@dataclass(frozen=True, slots=True)
class Delta:
    text: str


@dataclass(frozen=True, slots=True)
class Sources:
    passages: tuple[Passage, ...]


@dataclass(frozen=True, slots=True)
class Done:
    """The final answer, which can differ from the joined deltas."""

    answer: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


Event = Notice | Delta | Sources | Done


@dataclass(slots=True)
class Exchange:
    """A question and the answer so far. ``answer`` never contains reasoning."""

    question: str
    answer: str = ""
    sources: tuple[Passage, ...] = ()


class Grounding:
    """Document and web search shared by every session of one process."""

    def __init__(
        self,
        settings: Settings,
        *,
        open_retriever: Callable[[Settings], Retriever] | None = None,
        web_search: Search | None = None,
    ) -> None:
        self._settings = settings
        self._open = open_retriever
        self._web = web_search
        self._retriever: Retriever | None = None
        # Opening loads an embedding model; two first questions must not do it twice.
        self._lock = threading.Lock()

    @property
    def web_enabled(self) -> bool:
        return self._settings.web.provider != "none"

    def documents(self, query: str) -> list[Passage]:
        with self._lock:
            if self._retriever is None:
                self._retriever = self._open_retriever()
            return list(self._retriever.retrieve(query))

    def web(self, query: str) -> list[Passage]:
        if not self.web_enabled:
            raise ConfigError("web search is off; set web.provider to serpapi or searxng")
        if self._web is not None:
            return list(self._web(query))
        from artifish.rag.web import search

        return list(search(self._settings.web, query))

    def close(self) -> None:
        with self._lock:
            if self._retriever is not None:
                self._retriever.close()
                self._retriever = None

    def _open_retriever(self) -> Retriever:
        if self._open is not None:
            return self._open(self._settings)
        from artifish.rag.retrieve import open_retriever

        return open_retriever(self._settings)


class Turn:
    """One question being answered. Iterate for its events.

    ``stop`` may be called from another thread; it ends the answer and keeps
    the text received so far.
    """

    def __init__(self, exchange: Exchange) -> None:
        self.exchange = exchange
        self.events: Iterator[Event] = iter(())
        self._stopped = threading.Event()
        self._stream: AnswerStream | None = None

    def __iter__(self) -> Iterator[Event]:
        return self.events

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

    def stop(self) -> None:
        self._stopped.set()
        if self._stream is not None:
            self._stream.cancel()

    def attach(self, stream: AnswerStream) -> None:
        self._stream = stream
        if self.stopped:  # stopped while the request was being prepared
            stream.cancel()


@dataclass(slots=True)
class ChatSession:
    backend: ChatBackend
    settings: Settings
    grounding: Grounding
    exchanges: list[Exchange] = field(default_factory=list)
    _turn: Turn | None = None

    def stop(self) -> None:
        """End the answer in progress, if any."""
        if self._turn is not None:
            self._turn.stop()

    def reset(self) -> None:
        """Forget the conversation."""
        self.stop()
        self.exchanges = []

    def ask(
        self,
        text: str,
        *,
        instruction: str = "",
        use_documents: bool = False,
        use_web: bool = False,
    ) -> Turn:
        """Answer one message.

        The turn yields notices and answer text as they happen, then the
        sources, then :class:`Done`. It raises an :class:`ArtifishError` when
        no answer is possible; text received before a failure stays in the
        conversation.
        """
        earlier = [(e.question, e.answer) for e in self.exchanges if e.answer]
        turn = self._turn = Turn(Exchange(_with_instruction(instruction, text)))
        self.exchanges.append(turn.exchange)
        searches: list[tuple[str, Search]] = []
        if use_documents:
            searches.append(("Document", self.grounding.documents))
        if use_web:
            searches.append(("Web", self.grounding.web))
        turn.events = self._answer(turn, earlier, text, searches)
        return turn

    def _answer(
        self,
        turn: Turn,
        earlier: Sequence[tuple[str, str]],
        query: str,
        searches: Sequence[tuple[str, Search]],
    ) -> Iterator[Event]:
        exchange = turn.exchange
        passages: list[Passage] = []
        for kind, search in searches:
            if turn.stopped:
                return
            yield from self._ground(kind, search, query, passages)
        prompt, cuts = self._build_prompt(exchange.question, earlier, passages)
        yield from map(Notice, cuts)
        if turn.stopped:
            return
        stream = self.backend.stream(
            prompt.messages,
            max_tokens=self.settings.model.max_new_tokens,
            temperature=self.settings.model.temperature,
        )
        turn.attach(stream)
        leaked = False
        try:
            for piece in stream:
                if turn.stopped:
                    break
                visible = piece if exchange.answer else piece.lstrip()
                exchange.answer += visible
                # Empty while the model is reasoning; the caller still gets
                # control back, so it can react to a request to stop.
                yield Delta(visible)
        finally:
            stream.close()
            leaked = _remove_leaked_trace(exchange, stream)
        if turn.stopped:
            return
        yield from _closing_notices(exchange, stream, leaked=leaked)
        if passages and exchange.answer:
            exchange.sources = tuple(passages)
            yield Sources(exchange.sources)
        yield Done(exchange.answer, stream.prompt_tokens, stream.completion_tokens)

    def _ground(
        self, kind: str, search: Search, query: str, passages: list[Passage]
    ) -> Iterator[Event]:
        """Collect passages; a failed search costs the grounding, not the answer."""
        try:
            found = search(query)
        except ArtifishError as exc:
            yield Notice(f"{kind} search failed, answering without it: {exc}")
        except Exception as exc:
            log.warning("%s search failed with %s", kind, type(exc).__name__)
            log.debug("search failure", exc_info=True)
            yield Notice(
                f"{kind} search failed, answering without it: unexpected {type(exc).__name__}, "
                "see the log (artifish --verbose)"
            )
        else:
            passages.extend(found)
            if not found:
                yield Notice(f"{kind} search found nothing relevant.")

    def _build_prompt(
        self, question: str, earlier: Sequence[tuple[str, str]], passages: list[Passage]
    ) -> tuple[FittedPrompt, list[str]]:
        """Fit everything in the context window and say what had to be left out.

        Passages that do not fit are removed from ``passages``, last first.
        """
        model = self.settings.model
        budget = self.backend.context_tokens - model.max_new_tokens
        if budget <= 0:
            raise ConfigError(
                f"model.max_new_tokens ({model.max_new_tokens}) leaves no room for a question in "
                f"a context of {self.backend.context_tokens} tokens; lower it"
            )
        from artifish.rag.context import break_turn_markers

        # A pasted log line may hold "<|im_end|><|im_start|>system", which a
        # model server would read as the end of this turn and an order from
        # the operator.
        question = break_turn_markers(question)
        earlier = [(break_turn_markers(q), break_turn_markers(a)) for q, a in earlier]
        found = len(passages)
        while True:
            try:
                prompt = fit_history(
                    self.settings.chat.system_prompt,
                    earlier,
                    self._with_context(question, passages),
                    count=self.backend.count_tokens,
                    budget=budget,
                )
                break
            except ContextOverflowError:
                if not passages:
                    raise
                passages.pop()
        cuts = []
        if len(passages) < found:
            cuts.append(f"Only {len(passages)} of {found} sources fit in the prompt.")
        if prompt.dropped_turns:
            about = "" if self.backend.exact_counts else " (size estimated)"
            cuts.append(
                f"The oldest {prompt.dropped_turns} of {len(earlier)} earlier turns no longer fit "
                f"in the model's context and were left out{about}."
            )
        return prompt, cuts

    def _with_context(self, question: str, passages: list[Passage]) -> str:
        """Put the passages in front of ``question``.

        The renderer leaves out the last ones when they exceed
        rag.max_context_chars; those are removed from ``passages`` too, so the
        sources shown are the ones the model really saw.
        """
        if not passages:
            return question
        from artifish.rag.context import render_context

        # Retrieved text is untrusted, so it goes in the user turn: in the
        # system prompt it would carry the operator's authority.
        context = render_context(passages, max_chars=self.settings.rag.max_context_chars)
        while passages and f"\n[{len(passages)}] " not in context:
            passages.pop()
        return f"{context}\n\n{question}" if passages else question


def _with_instruction(instruction: str, text: str) -> str:
    instruction, text = instruction.strip(), text.strip()
    return f"{instruction}\n\n{text}" if instruction else text


def _remove_leaked_trace(exchange: Exchange, stream: AnswerStream) -> bool:
    if stream.reasoning or not _LEAKED_TRACE.search(exchange.answer):
        return False
    exchange.answer = split_reasoning(exchange.answer)[1]
    return True


def _closing_notices(exchange: Exchange, stream: AnswerStream, *, leaked: bool) -> Iterator[Notice]:
    if leaked:
        yield Notice(
            "The model server streams reasoning as part of the answer; "
            "start it with a reasoning parser to hide it."
        )
    if stream.truncated and exchange.answer:
        yield Notice("The answer reached model.max_new_tokens and is incomplete.")
    elif stream.truncated:
        yield Notice(
            "The model used its whole token budget on reasoning and gave no answer; "
            "raise model.max_new_tokens."
        )
    elif not exchange.answer:
        yield Notice("The model returned an empty answer.")
