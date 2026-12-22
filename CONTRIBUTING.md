# Contributing

```bash
make setup        # core and developer tools
make lint test    # what every pull request must pass
```

`make integration` installs the optional extras and runs the slower tests: it trains a tiny model on
CPU, indexes into Chroma, starts the chat UI and, if Docker is available, tests against Cassandra.

## Ground rules

- **Write the test first** and make sure it fails without your change.
- **Unit tests stay offline** and run on the core dependencies alone.
- **Import heavy libraries inside functions** using `artifish.deps.require`, so that `artifish --help`
  works on a laptop.
- **Fail with an `ArtifishError`** that tells the reader what to do. Do not swallow errors, and do not
  turn a failed measurement into a score of zero.
- **Treat model output, retrieved documents and web results as untrusted.** Accept known-good input;
  do not try to list the bad.
- **Never commit real logs.** Examples are invented and use documentation address ranges.
- **Check licences.** ArtiFish is Apache-2.0, so dependencies must not be GPL or AGPL.

## Releasing

1. Set `__version__` in `src/artifish/__init__.py` and add the section to `CHANGELOG.md`.
2. Merge to `main`.
3. Push the tag, for example `v1.0.0`. The release workflow runs CI, builds the packages and publishes
   the GitHub release using the changelog section as its notes.
