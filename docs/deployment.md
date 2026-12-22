# Deployment

ArtiFish serves models with [vLLM](https://docs.vllm.ai). It writes the command line and the service
files, checks that the server really answers, and manages adapters. It does not wrap vLLM: what it
generates can be read, edited and used without ArtiFish.

## Layout

Use two virtualenvs on the GPU server, because vLLM pins its own versions of PyTorch and
Transformers:

| Virtualenv | Contains |
| --- | --- |
| `/opt/vllm` | `vllm`, version 0.35 or a compatible one |
| `/opt/artifish` | `artifish` |

Start from [`examples/deploy/serve.yaml`](../examples/deploy/serve.yaml). Options on the command line
override it. Run the `artifish` commands below from `/opt/artifish`; only `serve run` needs to find
`vllm` on `PATH`.

## Size it first

```bash
artifish serve estimate serve.yaml --gpu-memory-gib 24
```

This prints how much memory one full-length request needs and how many fit. The usual limit is the
KV cache, not the weights. Lower `max_model_len` to what you really use before buying a larger GPU.

## Run it

```bash
PATH="$PATH:/opt/vllm/bin" artifish serve run serve.yaml             # in the foreground
artifish serve plan serve.yaml --format systemd -o deploy/systemd   # a hardened unit
artifish serve plan serve.yaml --format compose -o deploy/compose   # Docker Compose
```

Each format comes with `vllm.env.example` for the API key and the Hugging Face token. Secrets are
never written into the unit or compose file. A server on any address other than loopback refuses to
start without `VLLM_API_KEY`; clients send the same key as `endpoint.api_key`.

- **systemd:** the `vllm` user must be able to read the model and adapter files. If loading fails with
  a permission error, run `chmod -R a+rX` on their directory. After five failed starts within three
  hours the unit stops trying; fix the cause, then run `systemctl reset-failed artifish-vllm`.
- **Compose:** the container drops every capability except `DAC_READ_SEARCH`, which lets it read
  adapter files that only you can read.

## Check it

An open port proves very little. `serve check` tests liveness, the served names and a real
completion, and exits with an error if any of them fails:

```bash
artifish serve check --recipe serve.yaml --wait 600
artifish serve check --recipe serve.yaml --tools
```

`--tools` makes a **streamed** tool call. vLLM parses streamed and complete answers with different code,
so test the one your clients use.

In your own monitoring, use two separate signals. If the process is dead, restart it. If it is alive
but not ready, only take it out of rotation: a restart does not help when the cause is elsewhere, and
loading the weights again makes the wait longer.

### Reasoning models

Set `reasoning_parser` (for example `qwen3`), so that reasoning is separated from the answer. Without
it, the reasoning arrives as part of the answer in every client.

## Measure it

```bash
artifish serve bench --url http://127.0.0.1:8000/v1 --concurrency 1,4,16 -o bench/today
```

Every prompt is different unless you pass `--cached`, so the prefix cache does not flatter the
result. The report gives time to first token, throughput and failures per concurrency level. Servers
other than vLLM may need `--no-ignore-eos`.

## Adapters: promote and roll back

Keep the base model and the adapters separate. Rolling back is then a change of name and not a
redeployment.

1. Start the server with the candidate loaded: `--lora soc=outputs/soc/adapter`.
2. Evaluate the current model and the candidate on the same prompts, then compare them. `--adapter`
   records which files were evaluated; without it the promotion is refused.
   ```bash
   artifish eval run prompts.jsonl --model base --out runs/base
   artifish eval run prompts.jsonl --model soc --adapter outputs/soc/adapter --out runs/soc
   artifish eval gate runs/base runs/soc --out runs/gate.json
   ```
3. Promote it. The adapter must be the one that was evaluated, file for file.
   ```bash
   artifish adapter promote outputs/soc/adapter --name soc --gate-report runs/gate.json
   ```
4. Start clients with the active name. Clients that are already running keep the old one.
   ```bash
   ARTIFISH_ENDPOINT__MODEL=$(artifish adapter active) artifish chat web
   ```

To go back, run `artifish adapter rollback` and restart the clients the same way.

vLLM forgets adapters loaded at runtime when it restarts. Run `artifish adapter reload` afterwards.

Promotion needs `runtime_lora: true`, which lets every client that can reach the server load
adapters. Keep such a server on loopback or a trusted network, with an API key.

## Cassandra as the vector store

Set `rag.store: cassandra` and fill in the `cassandra` section. It needs Cassandra 5.0 or newer, for
its vector index.

- The keyspace and table are created if they do not exist. The default replication is for one node;
  in production use `NetworkTopologyStrategy` with three replicas per datacenter.
- Turn on `ssl` for any cluster on another machine. If you list hosts by address, their certificates
  must contain those addresses.
- The driver keeps trying to reconnect for as long as the process runs.

Changing the embedding model or chunk size needs `artifish rag ingest --rebuild`. The index records
the model that built it and refuses to be searched with another one.

## The chat page

`artifish chat web` listens on 127.0.0.1. To share it, set `chat.username` and `chat.password`, and
put a reverse proxy with TLS in front. See [Security](security.md) for the limits of that login.
