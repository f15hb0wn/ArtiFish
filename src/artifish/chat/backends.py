"""Where answers come from: a model server, or a model loaded in this process.

Both backends format prompts with the model's own chat template. A hand-written
prompt format that differs from the one used in training quietly ruins a model.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable, Generator, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

import httpx

from artifish.chat.history import ChatMessage, estimate_tokens
from artifish.config import ModelSettings, Settings
from artifish.deps import require
from artifish.errors import ArtifishError, ConfigError
from artifish.llm import ChatClient, ChatStream
from artifish.reasoning import CLOSE, OPEN, ReasoningFilter
from artifish.redact import redact

log = logging.getLogger(__name__)


class AnswerStream:
    """One answer in progress.

    Iterate for answer text, reasoning excluded. The other attributes are final
    once iteration ends. They live here rather than on the backend because one
    backend serves several people at the same time.
    """

    def __init__(self, source: ChatStream, cancel: Callable[[], None]) -> None:
        self._source = source
        self._cancel = cancel

    def __iter__(self) -> Iterator[str]:
        return iter(self._source)

    def cancel(self) -> None:
        """Stop generating. Safe to call from another thread, and more than once."""
        self._cancel()

    def close(self) -> None:
        """Stop and release the connection or the model. For the iterating thread."""
        self._cancel()
        events = iter(self._source)
        if isinstance(events, Generator):
            events.close()

    @property
    def reasoning(self) -> str:
        return self._source.reasoning

    @property
    def truncated(self) -> bool:
        return self._source.finish_reason == "length"

    @property
    def prompt_tokens(self) -> int | None:
        return self._source.prompt_tokens

    @property
    def completion_tokens(self) -> int | None:
        return self._source.completion_tokens


class ChatBackend(Protocol):
    name: str
    context_tokens: int
    exact_counts: bool

    def count_tokens(self, messages: Sequence[ChatMessage]) -> int: ...

    def stream(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float
    ) -> AnswerStream: ...

    def close(self) -> None: ...


class EndpointBackend:
    """Talks to an OpenAI-compatible server such as vLLM."""

    exact_counts = False

    def __init__(self, settings: Settings) -> None:
        self._endpoint = settings.endpoint
        self._top_p = settings.model.top_p
        self._client = ChatClient(settings.endpoint)
        self.context_tokens = settings.model.max_context_tokens
        # Replaced by the served name once the server has been asked for it.
        host = httpx.URL(settings.endpoint.base_url)
        self.name = (
            settings.endpoint.model or f"the model at {host.host}:{host.port or host.scheme}"
        )

    def count_tokens(self, messages: Sequence[ChatMessage]) -> int:
        return estimate_tokens(messages)

    def stream(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float
    ) -> AnswerStream:
        # Each answer gets its own connection, so closing it stops that answer
        # and nobody else's, even while the model is still reasoning and there
        # is no text to hand over.
        self.name = self._client.model
        client = ChatClient(self._endpoint)
        cancelled = threading.Event()
        source = client.stream(
            messages,
            model=self.name,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=self._top_p,
        )
        pieces = iter(source)

        def events() -> Iterator[str]:
            try:
                yield from pieces
            except Exception:
                # Closing the connection makes the pending read fail; that is
                # the point, not an error to report.
                if not cancelled.is_set():
                    raise
            finally:
                client.close()

        def cancel() -> None:
            cancelled.set()
            client.close()

        source._events = events()
        return AnswerStream(source, cancel)

    def close(self) -> None:
        self._client.close()


class LocalBackend:
    """Runs a transformers model, optionally with a LoRA adapter, in this process."""

    exact_counts = True

    def __init__(
        self, model: Any, tokenizer: Any, *, name: str, context_tokens: int, top_p: float = 1.0
    ) -> None:
        if not getattr(tokenizer, "chat_template", None):
            raise ConfigError(
                f"{name} has no chat template, so it cannot hold a conversation; "
                "choose an instruction-tuned model or an adapter trained with one"
            )
        self._model = model
        self._tokenizer = tokenizer
        self._top_p = top_p
        self.name = name
        self.context_tokens = min(context_tokens, _model_limit(model) or context_tokens)
        self._eos_ids = _eos_token_ids(model, tokenizer)
        self._special = _special_tokens(tokenizer)
        # One model cannot run two generations at once in the same process.
        self._busy = threading.Lock()

    @classmethod
    def load(cls, settings: Settings, *, adapter: Path | None = None) -> LocalBackend:
        """Load the configured model. Slow; reports problems as :class:`ConfigError`."""
        transformers = require("transformers", extra="train")
        torch = require("torch", extra="train")
        adapter_dir = _adapter_dir(adapter) if adapter else None
        source = _model_source(settings.model)
        token = settings.hub.token.get_secret_value() if settings.hub.token else None
        if adapter_dir is not None:
            _warn_on_other_base(adapter_dir, settings.model)
        # The adapter's tokenizer carries the chat template it was trained with.
        own_tokenizer = adapter_dir and (adapter_dir / "tokenizer_config.json").is_file()
        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                source, dtype="auto", token=token, **_placement(settings.model, torch)
            )
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(adapter_dir) if own_tokenizer else source, token=token
            )
        except (OSError, ValueError, torch.OutOfMemoryError) as exc:
            raise _load_error(source, exc) from exc
        if adapter_dir is not None:
            peft = require("peft", extra="train")
            try:
                model = peft.PeftModel.from_pretrained(model, str(adapter_dir))
            except (OSError, ValueError, RuntimeError) as exc:
                raise ConfigError(
                    f"cannot apply the adapter {adapter_dir} to {source}; it was probably "
                    f"trained on a different base model: {redact(str(exc))[:300]}"
                ) from exc
        model.eval()
        name = f"{Path(source).name} + {_adapter_name(adapter_dir)}" if adapter_dir else source
        return cls(
            model,
            tokenizer,
            name=name,
            context_tokens=settings.model.max_context_tokens,
            top_p=settings.model.top_p,
        )

    def count_tokens(self, messages: Sequence[ChatMessage]) -> int:
        return len(self._tokenizer(self._render(messages), add_special_tokens=False)["input_ids"])

    def stream(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float
    ) -> AnswerStream:
        stop = threading.Event()
        source = ChatStream(iter(()))
        source._events = self._generate(
            self._render(messages), max_tokens, temperature, stop, source
        )
        return AnswerStream(source, stop.set)

    def close(self) -> None:
        """Nothing to release: the model goes away with the process."""

    def _render(self, messages: Sequence[ChatMessage]) -> str:
        # A log or document that contains "<|im_start|>system" must stay text,
        # not become a turn of its own.
        safe = [{**m, "content": self._defuse(m["content"])} for m in messages]
        try:
            return str(
                self._tokenizer.apply_chat_template(
                    safe, tokenize=False, add_generation_prompt=True
                )
            )
        except Exception as exc:
            raise ConfigError(
                f"the chat template of {self.name} rejected the conversation "
                f"({redact(str(exc))[:200]}). Some models do not accept a system message; "
                'for those set chat.system_prompt to ""'
            ) from exc

    def _defuse(self, text: str) -> str:
        return self._special.sub(lambda match: f"{match[0][0]} {match[0][1:]}", text)

    def _generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stop: threading.Event,
        source: ChatStream,
    ) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        with self._busy:
            inputs = self._tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            inputs = inputs.to(self._model.device)
            source.prompt_tokens = int(inputs["input_ids"].shape[1])
            # Special tokens are removed below instead of here: some tokenizers
            # mark the think tags as special, and dropping those would show the
            # reasoning as if it were the answer.
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=False
            )
            outcome: dict[str, Any] = {}

            def run() -> None:
                try:
                    outcome["ids"] = self._model.generate(
                        **inputs,
                        **self._sampling(max_tokens, temperature),
                        streamer=streamer,
                        stopping_criteria=_stop_when(stop),
                    )
                except BaseException as exc:
                    outcome["error"] = exc
                finally:
                    # generate() only signals the end of the text when it succeeds.
                    streamer.text_queue.put(streamer.stop_signal)

            splitter = ReasoningFilter(primed=prompt.rstrip().endswith(OPEN))
            worker = threading.Thread(target=run, name="artifish-generate", daemon=True)
            worker.start()
            try:
                for raw in streamer:
                    # Yield even when there is nothing to show yet, so the
                    # consumer regains control while the model is reasoning.
                    yield splitter.feed(self._without_special_tokens(raw))
                worker.join()
                if error := outcome.get("error"):
                    raise ArtifishError(
                        f"the model failed while generating: {type(error).__name__}: "
                        f"{redact(str(error))[:300]}"
                    ) from error
                yield splitter.flush()
                new_ids = outcome["ids"][0, source.prompt_tokens :].tolist()
                source.completion_tokens = len(new_ids)
                finished = bool(new_ids) and new_ids[-1] in self._eos_ids
                source.finish_reason = (
                    "length" if len(new_ids) >= max_tokens and not finished else "stop"
                )
            finally:
                stop.set()
                worker.join()
                source.reasoning = splitter.reasoning

    def _without_special_tokens(self, text: str) -> str:
        return self._special.sub("", text)

    def _sampling(self, max_tokens: int, temperature: float) -> dict[str, Any]:
        options: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "eos_token_id": self._eos_ids,
            "pad_token_id": self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else self._eos_ids[0],
        }
        if temperature > 0:
            return {**options, "do_sample": True, "temperature": temperature, "top_p": self._top_p}
        return {**options, "do_sample": False, "temperature": None, "top_p": None, "top_k": None}


def _special_tokens(tokenizer: Any) -> re.Pattern[str]:
    """Matches every control token except the think tags.

    ``all_special_tokens`` alone is not enough: Llama 3 tokenizers list only
    the first and last token there, and their role markers just as added.
    """
    added = getattr(tokenizer, "added_tokens_decoder", {}).values()
    names = {*tokenizer.all_special_tokens, *(str(token) for token in added if token.special)}
    longest_first = sorted(names - {OPEN, CLOSE, ""}, key=len, reverse=True)
    # An empty alternation would match everywhere; "(?!)" matches nowhere.
    return re.compile("|".join(map(re.escape, longest_first)) or "(?!)")


def _stop_when(stop: threading.Event) -> Any:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Stop(StoppingCriteria):  # type: ignore[misc]
        def __call__(self, input_ids: Any, scores: Any, **_: Any) -> Any:
            return torch.full((input_ids.shape[0],), stop.is_set(), device=input_ids.device)

    return StoppingCriteriaList([Stop()])


def _model_limit(model: Any) -> int | None:
    limit = getattr(model.config, "max_position_embeddings", None)
    return limit if isinstance(limit, int) and limit > 0 else None


def _eos_token_ids(model: Any, tokenizer: Any) -> list[int]:
    """Every token that ends an answer.

    The generation config usually lists them all; the tokenizer's own is added
    because fine-tuned checkpoints often inherit a base model's list that lacks
    the end-of-turn token, and then the model never stops.
    """
    configured = getattr(model.generation_config, "eos_token_id", None)
    ids = list(configured) if isinstance(configured, (list, tuple)) else [configured]
    ids.append(tokenizer.eos_token_id)
    unique = [int(i) for i in dict.fromkeys(ids) if i is not None]
    if not unique:
        raise ConfigError("the model defines no end-of-sequence token, so answers would never end")
    return unique


def _placement(settings: ModelSettings, torch: Any) -> dict[str, Any]:
    if settings.load_in_4bit:
        if not torch.cuda.is_available():
            raise ConfigError("model.load_in_4bit needs an NVIDIA GPU; set it to false")
        require("bitsandbytes", extra="qlora")
        from transformers import BitsAndBytesConfig

        # "auto" may move layers to the CPU when memory is tight, which 4-bit
        # kernels cannot use; pin everything to one GPU and fail loudly instead.
        return {
            "device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16,
            ),
        }
    return {"device_map": "auto"} if torch.cuda.is_available() else {}


def _model_source(settings: ModelSettings) -> str:
    if settings.path is None:
        return settings.id
    if not settings.path.is_dir():
        raise ConfigError(f"model.path does not exist: {settings.path}")
    return str(settings.path)


def _adapter_dir(path: Path) -> Path:
    """Accept an adapter directory or the training run that contains one."""
    for candidate in (path, path / "adapter"):
        if (candidate / "adapter_config.json").is_file():
            return candidate.resolve()
    raise ConfigError(f"{path} is not an adapter: it has no adapter_config.json")


def _adapter_name(adapter_dir: Path) -> str:
    # Every training run calls the directory "adapter"; the run is what differs.
    return adapter_dir.parent.name if adapter_dir.name == "adapter" else adapter_dir.name


def _warn_on_other_base(adapter_dir: Path, settings: ModelSettings) -> None:
    try:
        config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ConfigError(f"{adapter_dir}/adapter_config.json is not valid JSON") from exc
    trained_on = str(config.get("base_model_name_or_path") or "")
    if trained_on and trained_on not in (settings.id, str(settings.path)):
        log.warning(
            "the adapter was trained on %s but the configured model is %s; "
            "answers will be poor if these are different models",
            trained_on,
            settings.path or settings.id,
        )


def _load_error(source: str, exc: Exception) -> ConfigError:
    if "Unrecognized configuration class" in str(exc):
        return ConfigError(
            f"{source} is not a plain text-generation checkpoint (it is probably multimodal) and "
            "cannot be loaded for local chat; serve it with vLLM and chat through the endpoint"
        )
    return ConfigError(f"cannot load {source}: {redact(str(exc))[:400]}")
