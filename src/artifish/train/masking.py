"""Turn conversations into token ids with labels on what the model should say.

Only assistant text is trained on, and it is trained *exactly as it will be
generated*: the context of every trained turn is what the tokenizer's own chat
template produces with ``add_generation_prompt=True``, which is what a server
sends to the model. Nothing here relies on ``{% generation %}`` markers, which
most published templates lack.

The spans come from comparing renderings. For an assistant turn, the prompt up
to that turn is normally a prefix of the conversation including it, and the
rest is what the model must produce. Two kinds of template break the simple
picture and are handled explicitly:

* Templates that rewrite history, for example by dropping the reasoning of
  earlier turns. The earlier turns then never look, inside the full
  conversation, the way they looked when generated, so the conversation is
  split into one training text per turn.
* Templates whose generation prompt already opens a ``<think>`` block that the
  rendered history omits. The model continues after the opening tag, so the
  completion must start inside the block and close it.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left, insort
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from artifish.errors import ConfigError, DataError
from artifish.reasoning import CLOSE, split_reasoning

IGNORE_INDEX = -100

Message = dict[str, Any]
#: ``render(messages, add_generation_prompt) -> text``
Render = Callable[[Sequence[Message], bool], str]

# Reasoning that a generation prompt opens for the model, or opens and closes
# to switch it off. The second notation is Gemma's.
_PRIMED = re.compile(
    r"(?:<think>\s*(?P<closed></think>\s*)?|(?P<channel><\|channel>thought\s*<channel\|>\s*))\Z"
)
_LEADING_BLOCK = re.compile(
    r"\s*(?:<think>(?P<body>.*?)</think>|<\|channel>thought.*?<channel\|>)\s*", re.DOTALL
)
_EMPTY_REASONING = re.compile(r"\s*(<think>)?\s*</think>")


@dataclass(frozen=True)
class TrainingText:
    """One text to train on and the character ranges the model should learn."""

    text: str
    spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Row:
    input_ids: list[int]
    labels: list[int]
    #: Length before cutting to ``max_length``, and labels lost by the cut.
    full_length: int
    cut: int = 0

    @property
    def trainable(self) -> int:
        # The first label is never predicted: there is no token before it.
        return sum(label != IGNORE_INDEX for label in self.labels[1:])


@dataclass
class Encoded:
    """A tokenised dataset and what had to be cut to fit ``max_length``."""

    rows: list[Row] = field(default_factory=list)
    truncated: list[int] = field(default_factory=list)
    untrainable: list[int] = field(default_factory=list)
    split: int = 0
    skips_reasoning: int = 0
    loses_reasoning: int = 0

    @property
    def longest(self) -> int:
        return max((row.full_length for row in self.rows), default=0)


def assistant_texts(
    messages: Sequence[Message],
    render: Render,
    *,
    stop_tokens: Sequence[str],
    eos_token: str | None,
) -> list[TrainingText]:
    """Texts whose spans cover every assistant turn, end-of-turn token included."""
    texts: list[TrainingText] = []
    for index, message in enumerate(messages):
        # A server never asks the model to speak before anyone else has, so an
        # opening assistant message is context, not something to learn.
        if message.get("role") != "assistant" or index == 0:
            continue
        prompt, completion = _turn(messages, index, render)
        _require_answer(message, completion)
        completion, end = _close_turn(completion, stop_tokens, eos_token)
        span = (len(prompt), len(prompt) + end)
        if texts and prompt.startswith(texts[-1].text):
            earlier = texts.pop().spans
            texts.append(TrainingText(prompt + completion, (*earlier, span)))
        else:
            texts.append(TrainingText(prompt + completion, (span,)))
    return texts


def _turn(messages: Sequence[Message], index: int, render: Render) -> tuple[str, str]:
    """The served prompt for one assistant turn and the text that completes it."""
    prompt = render(messages[:index], True)
    rendered = render(messages[: index + 1], False)
    if rendered.startswith(prompt):
        return prompt, rendered[len(prompt) :]
    primed = _PRIMED.search(prompt)
    if primed and rendered.startswith(prompt[: primed.start()]):
        answer = rendered[primed.start() :]
        block = _LEADING_BLOCK.match(answer)
        if block:
            answer = answer[block.end() :]
        if primed["closed"] or primed["channel"]:
            return prompt, answer
        reasoning = (block["body"] or "").strip() if block else _reasoning_of(messages[index])
        if answer.lstrip().startswith(CLOSE):
            return prompt, reasoning + answer.lstrip()
        # Tag layout of the public reasoning templates.
        return prompt, f"{reasoning}\n{CLOSE}\n\n{answer.lstrip()}"
    raise ConfigError(
        "the chat template renders an assistant turn differently from its own generation prompt, "
        "so there is no way to tell which tokens the model would generate; use a model whose "
        "template is consistent, or set training.train_on: all"
    )


def _require_answer(message: Message, completion: str) -> None:
    """Catch templates that silently render plain text content as nothing."""
    answer = str(message.get("content") or "").rpartition(CLOSE)[2]
    if _squash(answer) not in _squash(completion):
        raise ConfigError(
            "the chat template does not render the text of the assistant turn (templates of "
            "vision models may expect a list of parts); this model cannot be tuned on text chats"
        )


def _squash(text: str) -> str:
    return "".join(text.split())


def _reasoning_of(message: Message) -> str:
    explicit = message.get("reasoning_content")
    if isinstance(explicit, str):
        return explicit.strip()
    return split_reasoning(str(message.get("content") or ""))[0]


def _close_turn(
    completion: str, stop_tokens: Sequence[str], eos_token: str | None
) -> tuple[str, int]:
    """Return the completion and how much of it to learn, up to its stop token.

    Without a stop token in the trained span the model never learns to finish.
    Whitespace that templates put after it belongs to the next turn.
    """
    body = completion.rstrip()
    if any(token and body.endswith(token) for token in stop_tokens):
        return completion, len(body)
    if not eos_token:
        raise ConfigError(
            "the chat template does not end assistant turns with a special token and the "
            "tokenizer has no eos_token, so the model would never learn to stop"
        )
    return completion + eos_token, len(completion) + len(eos_token)


def template_renderer(tokenizer: Any, tools: list[Any] | None = None) -> Render:
    """Render with the tokenizer's own chat template, the one the server uses.

    ``tools`` are the function definitions a server would put in the prompt for
    this conversation; examples may carry them under a top-level ``tools`` key.
    """
    import jinja2

    separate = "reasoning_content" in str(tokenizer.chat_template)

    def render(messages: Sequence[Message], add_generation_prompt: bool) -> str:
        try:
            text = tokenizer.apply_chat_template(
                [_as_served(m, separate_reasoning=separate) for m in messages],
                tools=tools or None,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        except (jinja2.TemplateError, TypeError) as exc:
            raise DataError(f"the chat template rejected the conversation: {exc}") from exc
        return str(text)

    return render


def _as_served(message: Message, *, separate_reasoning: bool) -> Message:
    """The message in the form servers hand to templates.

    Tool arguments are objects there, not JSON strings. Newer templates take the
    reasoning as its own field and would put an inline block after an empty one.
    """
    message = dict(message)
    if isinstance(message.get("tool_calls"), list):
        message["tool_calls"] = [_parse_arguments(call) for call in message["tool_calls"]]
    content = message.get("content")
    if (
        separate_reasoning
        and message.get("role") == "assistant"
        and not message.get("reasoning_content")
        and isinstance(content, str)
        and CLOSE in content
    ):
        message["reasoning_content"], message["content"] = split_reasoning(content)
    return message


def _parse_arguments(call: Any) -> Any:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
        return call
    try:
        arguments = json.loads(function["arguments"])
    except json.JSONDecodeError:
        return call
    return {**call, "function": {**function, "arguments": arguments}}


def encode_text(item: TrainingText, tokenizer: Any, max_length: int) -> Row:
    """Tokenise the whole text once and label the tokens inside its spans.

    One pass keeps the ids identical to what the template tokenises to;
    tokenising the pieces separately would not, for tokenizers that treat the
    start of a text specially.
    """
    encoded = tokenizer(item.text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    labels = [IGNORE_INDEX] * len(ids)
    spans = iter(item.spans)
    span = next(spans, None)
    for position, (start, end) in enumerate(encoded["offset_mapping"]):
        while span is not None and start >= span[1]:
            span = next(spans, None)
        if span is None:
            break
        if span[0] <= start < end <= span[1]:
            labels[position] = ids[position]
    cut = sum(label != IGNORE_INDEX for label in labels[max_length:])
    return Row(ids[:max_length], labels[:max_length], len(ids), cut)


def encode_examples(
    examples: Sequence[dict[str, Any]], tokenizer: Any, *, max_length: int, train_on: str
) -> Encoded:
    """Tokenise a dataset; indexes in the result refer to ``examples``."""
    check_tokenizer(tokenizer)
    stop_tokens = special_tokens(tokenizer)
    result = Encoded()
    for index, example in enumerate(examples):
        messages = example["messages"]
        render = template_renderer(tokenizer, example.get("tools"))
        try:
            if train_on == "all":
                text = render(messages, False)
                texts = [TrainingText(text, ((0, len(text)),))]
            else:
                texts = assistant_texts(
                    messages, render, stop_tokens=stop_tokens, eos_token=tokenizer.eos_token
                )
        except (DataError, ConfigError) as exc:
            raise type(exc)(f"example {index + 1}: {exc}") from exc
        encoded = [encode_text(text, tokenizer, max_length) for text in texts]
        # Turns that were cut off entirely would only contribute an empty loss.
        kept = [row for row in encoded if row.trainable]
        result.rows.extend(kept)
        result.split += len(texts) > 1
        if any(row.cut for row in encoded):
            result.truncated.append(index)
        if not kept:
            result.untrainable.append(index)
        if train_on == "assistant":
            result.skips_reasoning += any(
                _EMPTY_REASONING.match(t.text, t.spans[-1][0]) is not None for t in texts
            )
            result.loses_reasoning += _loses_reasoning(messages, texts)
    return result


def _loses_reasoning(messages: Sequence[Message], texts: Sequence[TrainingText]) -> bool:
    wanted = [_squash(_reasoning_of(m)) for m in messages if m.get("role") == "assistant"]
    if not any(wanted):
        return False
    learned = _squash("".join(t.text[start:end] for t in texts for start, end in t.spans))
    return any(reasoning not in learned for reasoning in wanted)


def check_tokenizer(tokenizer: Any) -> None:
    """Refuse tokenizers that cannot produce faithful labels."""
    if not getattr(tokenizer, "chat_template", None):
        raise ConfigError(
            "the tokenizer has no chat template, so training text could not match what a server "
            "sends; use an instruction-tuned model, or save a chat template with the tokenizer"
        )
    if not getattr(tokenizer, "is_fast", False):
        raise ConfigError(
            "the tokenizer has no fast (Rust) version, which is needed to map text to tokens"
        )


def special_tokens(tokenizer: Any) -> list[str]:
    added = tokenizer.added_tokens_decoder.values()
    # Ordinary added tokens such as </tool_call> are content, not a stop.
    return sorted({*tokenizer.all_special_tokens, *(str(t) for t in added if t.special)})


def pack_rows(rows: Sequence[Row], max_length: int) -> list[list[Row]]:
    """Group rows into bins of at most ``max_length`` tokens, best fit, longest first."""
    bins: list[list[Row]] = []
    free: list[tuple[int, int]] = []  # sorted (tokens left, bin number)
    for row in sorted(rows, key=lambda r: len(r.input_ids), reverse=True):
        size = len(row.input_ids)
        slot = bisect_left(free, (size, 0))
        if slot < len(free):
            space, number = free.pop(slot)
            bins[number].append(row)
        else:
            space, number = max_length, len(bins)
            bins.append([row])
        insort(free, (space - size, number))
    return bins
