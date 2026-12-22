# ArtiFish

Toolkit for tuning, evaluating, grounding and deploying open-weight language models in cybersecurity.
Details, resources and discussions are at [ArtiFish.dev](https://ArtiFish.dev).

ArtiFish covers the whole loop as one command-line tool:

```text
logs and documents ──> data ──> train ──> serve ──> eval ──> gate ──> promote ──> chat
                         └──────────────> rag ────────────────────────────────────┘
```

| Command | What it does |
| --- | --- |
| `artifish data` | Turn logs and CSVs into chat examples; pseudonymise, deduplicate, balance and split them |
| `artifish train` | Train a LoRA or QLoRA adapter from a YAML recipe, after checking that it will work |
| `artifish eval` | Score a model on your prompts and decide whether a candidate really is better |
| `artifish rag` | Index documents in Chroma or Cassandra, search them, and measure the search |
| `artifish serve` | Plan, start, check and benchmark a vLLM server |
| `artifish adapter` | Promote an adapter that passed its gate; roll back in one command |
| `artifish chat` | Chat in the browser or terminal, with document and web search |
| `artifish doctor` | Show what is installed, configured and reachable |

## Install

Python 3.11 or newer. The core is small and needs no GPU: data preparation, evaluation, the gate,
benchmarks and deployment helpers all run on a laptop.

```bash
git clone https://github.com/f15hb0wn/ArtiFish && cd ArtiFish
python -m venv .venv && source .venv/bin/activate
pip install -e .
artifish doctor
```

Add only what you need, for example `pip install -e '.[rag,chat]'`:

| Extra | For |
| --- | --- |
| `train` | LoRA training, merging and local inference |
| `qlora` | The same with 4-bit weights, for consumer NVIDIA GPUs |
| `unsloth` | The Unsloth trainer. It pins older libraries, so give it its own virtualenv |
| `rag` | Chroma, embedding models, and PDF, Word, PowerPoint and Excel files |
| `ocr` | Scanned PDFs. Also needs the Tesseract program |
| `cassandra` | Cassandra 5 as the vector store, and reading logs from a cluster |
| `chat` | The browser chat |
| `local` | Chat with a model loaded in the same process, without a server |
| `hub` | Downloads from Hugging Face |

[vLLM](https://docs.vllm.ai) also pins its own versions of these libraries. Install it in a separate
virtualenv on the GPU server.

## A complete run

This uses the invented logs in [`examples/data`](examples/data). Training and serving need a GPU;
everything else does not.

**1. Build a dataset.** Addresses, accounts, hosts and credentials are replaced with consistent
stand-ins. Names that cannot be recognised by their form go in a protect file.

```bash
artifish data syslog examples/data/syslog_sample.jsonl --products examples/data/products \
  --protect examples/data/protect.yaml -o outputs/data/all.jsonl
artifish data dedup outputs/data/all.jsonl -o outputs/data/unique.jsonl
artifish data balance outputs/data/unique.jsonl -o outputs/data/balanced.jsonl
artifish data split outputs/data/balanced.jsonl --train data/train.jsonl --eval data/eval.jsonl
artifish data stats data/train.jsonl
```

**2. Train an adapter.** `check` finds problems, such as answers that would be cut off, before the
GPU is busy.

```bash
artifish train check recipes/small-qlora.yaml
artifish train run recipes/small-qlora.yaml --set output_dir=outputs/soc
```

**3. Serve the base model and the candidate side by side.** `vllm` must be on `PATH`; append its
virtualenv, here `/opt/vllm`.

```bash
PATH="$PATH:/opt/vllm/bin" artifish serve run examples/deploy/serve.yaml \
  --lora soc=outputs/soc/adapter
# in a second terminal:
artifish serve check --recipe examples/deploy/serve.yaml --tools --wait 600
```

**4. Compare them.** The gate exits with status 10 unless the improvement is real, large enough, and
no category got worse.

```bash
artifish eval run examples/eval/security-prompts.jsonl --model base --out runs/base
artifish eval run examples/eval/security-prompts.jsonl --model soc \
  --adapter outputs/soc/adapter --out runs/soc
artifish eval gate runs/base runs/soc --out runs/gate.json
```

**5. Promote it.** The gate report must be for exactly these adapter files. `rollback` returns to
the previous adapter, which stays loaded.

```bash
artifish adapter promote outputs/soc/adapter --name soc --gate-report runs/gate.json
ARTIFISH_ENDPOINT__MODEL=$(artifish adapter active) artifish chat web
```

## Search your documents

```bash
artifish rag ingest --data-dir ~/runbooks
artifish rag query "how do we isolate a host?"
artifish chat web
```

Only new and changed files are indexed again. Before you retrain a model because its answers are
wrong, measure whether the right passage reaches it at all: `artifish rag eval`.

## Settings

Copy [`settings.example.yaml`](settings.example.yaml) to `settings.yaml`, or use environment
variables such as `ARTIFISH_ENDPOINT__BASE_URL`. Any server with an OpenAI-compatible API works for
chat and evaluation.

The default model is `Qwen/Qwen3-1.7B`, which has an open licence and fits small GPUs. Any causal
language model that Transformers supports and that ships a chat template can be used instead.

## Guides

- [Tuning guide](docs/tuning-guide.md): what makes the most difference, and what fails quietly
- [Deployment](docs/deployment.md): vLLM with systemd or Docker Compose, health checks, rollback
- [Security](docs/security.md): what ArtiFish protects against, and what it does not
- [Migrating from 0.1](docs/migrating.md)
- [Contributing](CONTRIBUTING.md) and the [changelog](CHANGELOG.md)

## The original scripts

The standalone scripts from 0.1 were replaced by the commands above;
[Migrating from 0.1](docs/migrating.md) says which one replaces each. They remain available in the
[git history](https://github.com/f15hb0wn/ArtiFish/tree/a8f95162f7a137b3d502c521cd2754c0c7ce933d). The public datasets and models made with them are on
[WitFoo's Hugging Face page](https://huggingface.co/witfoo).

## Licence

[Apache-2.0](LICENSE)
