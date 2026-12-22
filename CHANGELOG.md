# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-22

ArtiFish is now an installable package with one command, `artifish`, instead of scripts that were
edited before each run. See [Migrating from 0.1](https://github.com/f15hb0wn/ArtiFish/blob/main/docs/migrating.md).

### Added

- **Data:** converters for CSV files and parsed logs, consistent pseudonymisation, near-duplicate
  removal, balancing, and train/eval splits that keep related examples on one side.
- **Training:** YAML recipes for LoRA and QLoRA, a check that runs before the GPU is used,
  assistant-only loss, resume, merge, and a manifest that records how every adapter was made.
- **Evaluation:** rule and judge scoring with repeated samples, a promotion gate based on paired
  differences, and reliability over repeated attempts.
- **Retrieval:** Chroma, Cassandra 5 and in-memory stores, incremental indexing, reranking, web search
  through SerpApi or SearXNG, and retrieval metrics.
- **Serving:** vLLM command, systemd and Compose generation, memory estimates, readiness checks that
  include streamed tool calls, and a benchmark.
- **Adapters:** gated promotion and one-command rollback.
- **Chat:** browser and terminal chat with sources, document search and web search, against a server
  or a local model.
- `artifish doctor`, tests, continuous integration, and releases with checksums and attestations.

### Changed

- Any model with a chat template can be used, not only Llama 3. The default is `Qwen/Qwen3-1.7B`.
- Unsloth is optional.
- Python 3.11 or newer is required.

### Security

- The chat page listens on loopback, and needs a login to listen anywhere else. Some 0.1 chatbots
  listened on every address with a published default password.
- TLS certificates of Cassandra clusters are verified.
- Retrieved text and model answers are treated as untrusted.

### Removed

- The scripts in `RAG`, `chatbots`, `dataset-creation` and `fine-tuning`, with their
  `requirements.txt` and `settings.yaml.example.yaml`. They remain available in the
  [git history](https://github.com/f15hb0wn/ArtiFish/tree/a8f95162f7a137b3d502c521cd2754c0c7ce933d).

[1.0.0]: https://github.com/f15hb0wn/ArtiFish/releases/tag/v1.0.0
