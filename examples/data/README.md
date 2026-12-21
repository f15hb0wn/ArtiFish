# Data example

`syslog_sample.jsonl` holds 42 parsed log records from five sources. Everything in it is invented:
the company, its people, and the addresses, which come from the documentation and private ranges.

The records go through the same steps as real data. From the repository root:

```bash
artifish data syslog examples/data/syslog_sample.jsonl --products examples/data/products \
  --protect examples/data/protect.yaml -o outputs/data/all.jsonl
artifish data validate outputs/data/all.jsonl
artifish data dedup outputs/data/all.jsonl -o outputs/data/unique.jsonl
artifish data balance outputs/data/unique.jsonl --cap 0.25 -o outputs/data/balanced.jsonl
artifish data split outputs/data/balanced.jsonl \
  --train outputs/data/train.jsonl --eval outputs/data/eval.jsonl
artifish data stats outputs/data/train.jsonl
```

`data syslog` turns every record into three examples (write the fields as JSON, name the product,
explain the message) and replaces addresses, accounts, hosts, the company and credentials with
stand-ins. The same value gets the same stand-in throughout one run. `protect.yaml` lists the names
that cannot be recognised by their form alone; for real data this list decides how good the result
is, so review a sample of the output before you train on it or share it.
