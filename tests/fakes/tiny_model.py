"""A random two-layer Llama and its tokenizer, built offline in about a second.

It answers nonsense, but it is a real model directory: transformers, peft and
servers load it like any other. Needs the ``train`` extra.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

IM_START, IM_END, END = "<|im_start|>", "<|im_end|>", "<|endoftext|>"

#: Plain ChatML: every turn looks the same wherever it stands.
CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content or '' }}"
    "{% for c in m.tool_calls or [] %}<call>{{ c.function | tojson }}</call>{% endfor %}"
    "<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

#: Reasoning style: only the last answer has a think block, history loses it.
REWRITES_HISTORY = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{% set c = m.content.split('</think>')[-1].lstrip('\n') %}"
    "{% if m.role == 'assistant' and loop.last %}<think>\n"
    "{{ m.content.split('</think>')[0].split('<think>')[-1].strip() if '</think>' in m.content }}"
    "\n</think>\n\n{{ c }}{% else %}{{ c }}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

#: The generation prompt opens the think block; rendered answers never show it.
PRIMES_THINKING = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{{ m.content.split('</think>')[-1].lstrip('\n') }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}"
)

_CORPUS = [
    "You are a careful cybersecurity assistant.",
    "Extract the source address from this syslog line and answer in JSON.",
    "Jan 12 06:25:43 fw01 sshd[4721]: Failed password for root from 10.0.0.5 port 51122 ssh2",
    "system user assistant tool",
    '{"source_ip": "10.0.0.5", "action": "blocked", "severity": "high"}',
]


def build_tokenizer(chat_template: str | None = CHATML) -> Any:
    """A byte-level BPE tokenizer, so any text survives a round trip."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=[END, IM_START, IM_END],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    raw.train_from_iterator(_CORPUS * 3, trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token=IM_END, pad_token=END)
    tokenizer.chat_template = chat_template
    return tokenizer


def build_tiny_model(
    directory: Path | str, *, chat_template: str | None = CHATML, seed: int = 0
) -> Path:
    """Save the model and tokenizer to ``directory`` and return it."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    directory = Path(directory)
    tokenizer = build_tokenizer(chat_template)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
        bos_token_id=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]):  # leave the caller's random state alone
        torch.manual_seed(seed)
        model = LlamaForCausalLM(config)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory
