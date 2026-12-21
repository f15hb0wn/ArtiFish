# Evaluation example

`security-prompts.jsonl` holds 24 original prompts in four categories: `log_parsing`, `triage`,
`knowledge` and `safety`. All addresses, hosts and people are invented.

```bash
artifish eval run examples/eval/security-prompts.jsonl --model base-model --out runs/base
artifish eval run examples/eval/security-prompts.jsonl --model my-adapter --out runs/my-adapter
artifish eval gate runs/base runs/my-adapter
artifish eval report runs/my-adapter --baseline runs/base
```

The set shows the format and catches gross failures. It is too small to detect modest
improvements: the gate prints how many prompts your comparison would need. Write prompts from your
own work, keep them out of the training data, and aim for at least 100.

An unchanged model passes the gate by luck in roughly 3 of 100 attempts. If you try many candidates
against one prompt set, confirm the winner on prompts you did not use to choose it.

## Format

One JSON object per line:

| Key | Meaning |
| --- | --- |
| `id` | Unique name |
| `category` | Reported separately; the gate blocks a drop in any category |
| `messages` | Chat messages, ending with the question |
| `checks` | Optional rules scored without a judge (below) |
| `reference` | Optional model answer for the judge |

A prompt with only `checks` never uses the judge. A prompt without `checks` needs one. With `checks`
and a `reference`, the score is the mean of both when a judge is configured, and the checks alone
otherwise.

Each check takes an optional `name` for reports and a `weight` (default 1). The prompt's score is the
weighted mean, and it passes only when every check passes.

| `type` | Options | Passes when |
| --- | --- | --- |
| `exact` | `value`, `case_sensitive` | The whole answer equals `value` |
| `contains` | `value` (text or list), `match` (`all` or `any`), `case_sensitive` | The text occurs; `all` gives partial credit |
| `not_contains` | `value` (text or list), `case_sensitive` | None of the texts occurs |
| `regex` | `pattern`, `flags` (from `ims`, default `i`) | The pattern is found |
| `json_valid` | | The answer is a JSON object or array, bare or in a code fence |
| `json_fields` | `fields` | The JSON object contains these values; extra keys are fine; partial credit per field |
| `numeric` | `value`, `tolerance` | The last number in the answer is close enough |
| `choice` | `value`, `options` (default `ABCD`) | The answer settles on this letter |
| `max_words` | `value` | The answer is no longer than this |

Reasoning traces are removed before scoring. An empty answer scores 0 whatever its checks say.
