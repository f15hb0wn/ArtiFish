"""The sentence-transformers wrappers, with tiny random models built offline."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("sentence_transformers")

from artifish.errors import ConfigError
from artifish.rag.embed import SentenceTransformerEmbedder
from artifish.rag.rerank import CrossEncoderReranker

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)


@pytest.fixture(scope="module")
def bert(tmp_path_factory):
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("models")
    sentence = "represent this sentence for searching relevant passages : vpn reset printer"
    vocabulary = f"[PAD] [UNK] [CLS] [SEP] [MASK] {sentence}".split()
    (root / "vocab.txt").write_text("\n".join(vocabulary))
    tokenizer = BertTokenizerFast(str(root / "vocab.txt"))
    config = BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        num_labels=1,
    )
    for name, kind in (("encoder", BertModel), ("ranker", BertForSequenceClassification)):
        kind(config).save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)
    return root


def save_embedder(bert, path, prompts=None):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

    layers = Transformer(str(bert / "encoder"))
    model = SentenceTransformer(modules=[layers, Pooling(16)], prompts=prompts, device="cpu")
    model.save_pretrained(str(path))
    return str(path)


def test_vectors_are_normalised_and_queries_are_prefixed(bert, tmp_path):
    known = SentenceTransformerEmbedder(save_embedder(bert, tmp_path / "bge-base-en-v1.5"))
    plain = SentenceTransformerEmbedder(save_embedder(bert, tmp_path / "plain"))
    assert known.dimension == 16
    for embedder in (known, plain):
        for vector in [
            *embedder.embed_documents(["vpn", "printer reset"]),
            embedder.embed_query("vpn"),
        ]:
            assert math.sqrt(sum(v * v for v in vector)) == pytest.approx(1.0, abs=1e-5)
    prefix = "Represent this sentence for searching relevant passages: "
    expected = plain.embed_query(f"{prefix}vpn")
    assert known.embed_query("vpn") == pytest.approx(expected, abs=1e-5)
    assert known.embed_query("vpn") != pytest.approx(plain.embed_query("vpn"), abs=1e-3)
    assert known.embed_documents(["vpn"])[0] == pytest.approx(
        plain.embed_documents(["vpn"])[0], abs=1e-5
    )


def test_prompts_stored_with_the_model_are_used(bert, tmp_path):
    prompts = {"query": "vpn ", "document": "reset "}
    own = SentenceTransformerEmbedder(save_embedder(bert, tmp_path / "own", prompts))
    plain = SentenceTransformerEmbedder(save_embedder(bert, tmp_path / "plain"))
    assert own.embed_query("printer") == pytest.approx(plain.embed_query("vpn printer"), abs=1e-5)
    assert own.embed_documents(["printer"])[0] == pytest.approx(
        plain.embed_query("reset printer"), abs=1e-5
    )


def test_cross_encoder_scores_each_text(bert):
    scores = CrossEncoderReranker(str(bert / "ranker")).scores("vpn", ["reset", "printer", "vpn"])
    assert scores is not None
    assert len(scores) == 3
    assert all(isinstance(score, float) and 0.0 <= score <= 1.0 for score in scores)


def test_unloadable_models_name_the_setting(tmp_path):
    with pytest.raises(ConfigError, match=r"rag\.embedding_model"):
        SentenceTransformerEmbedder(str(tmp_path / "none")).embed_query("q")
    with pytest.raises(ConfigError, match=r"rag\.reranker_model"):
        CrossEncoderReranker(str(tmp_path / "none")).scores("q", ["t"])
