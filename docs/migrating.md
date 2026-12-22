# Migrating from 0.1

Version 0.1 was a set of scripts that were edited before each run. Version 1.0 is one command with a
settings file. The scripts were removed; they remain available in the
[git history](https://github.com/f15hb0wn/ArtiFish/tree/a8f95162f7a137b3d502c521cd2754c0c7ce933d).

| 0.1 script | 1.0 command |
| --- | --- |
| `dataset-creation/precinct-to-syslog-dataset.py` | `artifish data precinct` |
| `dataset-creation/syslog-to-parser-code.py` | `artifish data parsers` |
| `fine-tuning/download-model.py` | `artifish train download` |
| `fine-tuning/unsloth-llama3-fine-tune-*.py` | `artifish train run` with a recipe |
| `RAG/create_database_*.py` | `artifish rag ingest` |
| `chatbots/*-rag-and-web-enabled.py` | `artifish chat web` |
| `chatbots/*-chatbot.py` | `artifish chat web`, with `--local` to run without a server |

## Settings

A 0.1 `settings.yaml` still works. `HUGGINGFACE_TOKEN`, `SERPAPI_KEY`, `DOWNLOAD_DIR`, `MODEL_ID`,
`CHROMA_DB_PATH`, `DATA_DIR`, `CASSANDRA_CONTACT_POINTS`, `CASSANDRA_KEYSPACE` and `DB_LOGS_DIR` are
read as their new equivalents. For new setups, start from `settings.example.yaml`.

## Datasets

Training data is now JSONL with a `messages` list. The two 0.1 scripts wrote different kinds of CSV:

```bash
# output.csv from precinct-to-syslog-dataset.py
artifish data convert output.csv --backslash-escapes -o outputs/data/converted.jsonl
# training_data.csv from syslog-to-parser-code.py
artifish data convert training_data.csv -o outputs/data/converted.jsonl
```

`convert` does not hide anything. If the data came from real systems, sanitise it before you train on
it, and list the names that cannot be recognised by their form in a protect file
([example](../examples/data/protect.yaml)):

```bash
artifish data sanitize outputs/data/converted.jsonl --protect protect.yaml -o data/all.jsonl
```

## What will be different

- **Existing indexes must be rebuilt.** Run `artifish rag ingest`. A 0.1 index does not record which
  embedding model made it.
- **The chat page listens on 127.0.0.1 only.** Some 0.1 chatbots listened on every address, on port
  80, with a password that is published in this repository. If one of them is still running, stop it
  or change its password.
- **Certificates are verified** when reading from a Precinct cluster. Set `cassandra.ca_cert` for a
  private authority.
- **The prompt format is the model's own.** 0.1 wrote the Llama 3 format by hand. A model tuned that
  way keeps working if its tokenizer has a chat template, but compare it with `artifish eval`.
- **Unsloth is optional.** Transformers and PEFT are the default. Set `backend: unsloth` in a recipe to
  use it, in a virtualenv of its own.
- **Python 3.11 or newer** is required, and Conda, Pandoc, LibreOffice and Poppler are not.
