# Security

Report a vulnerability privately through **Security > Report a vulnerability** on the GitHub
repository, or, if that is not offered, open an issue that asks for a private contact and contains no
details.

## What ArtiFish does

**Services.** The chat page and generated vLLM servers listen on loopback. Any other address needs a
login or an API key; without one they refuse to start.

**Untrusted text.** Documents, web pages and model answers can carry instructions or markup.

- Retrieved passages are put in the prompt as single lines of JSON, marked as untrusted, with chat
  control tokens broken up.
- Answers are shown as Markdown without raw HTML or remote images. A content security policy keeps
  the page from loading or sending anything to other sites.

**Secrets.** Keys come from the environment or `settings.yaml`, which git ignores. They are masked in
logs and error messages, and generated service files only refer to them.

**Training data.** `artifish data` replaces addresses, accounts, hosts, organisations and credentials
with consistent stand-ins before it writes anything.

**Models.** Code shipped inside a model repository is never run. Adapters are served only in the
safetensors format, because loading the older one can run code.

**Releases.** Release files come with checksums and a build attestation:

```bash
gh attestation verify artifish-1.0.0-py3-none-any.whl --repo f15hb0wn/ArtiFish
```

## What it does not do

- **It cannot make a model ignore hostile text.** Framing helps the model tell evidence from
  instructions, but a persuasive document can still mislead it. Do not let an answer trigger an
  action without a person or a separate rule in between.
- **Pseudonymised is not anonymous.** Names that look like ordinary words are only found if they are
  in your protect file. Read a sample of every dataset before training on it or sharing it. A model
  can repeat what it was trained on.
- **The chat login is basic.** There is one shared account and no limit on attempts. On a shared
  network, let the reverse proxy handle sign-in and rate limits.
- **Web search sends the question to the search provider.** It is off by default.
- **Rated answers are stored** in `chat.feedback_dir` with their questions, readable only by the user
  running the server.
- **`runtime_lora` trusts every client.** Anyone who can reach that vLLM server can load adapters.
