# Tuning guide

Advice for a fine-tuning project, and the reasons behind ArtiFish's defaults.

## Try the cheap levers first

Work down this list and stop as soon as the result is good enough:

1. **Prompt.** Put the exact output format, and the schema if there is one, in the prompt.
2. **Retrieval.** When a model half-knows something, or the facts change, putting the right
   passage in front of it usually beats teaching it. It takes minutes to change and it can cite
   its source. Tune retrieval on its own with `artifish rag eval` before touching the model.
3. **Fine-tuning.** Best for behaviour: format, tone, house style, when to call a tool, when to
   refuse. It is a poor way to store facts, which go stale and cannot be cited.

Build the evaluation set before any of them. Without it you cannot tell which lever worked.

## Data

- **Balance the families.** When one kind of example dominates, the others get worse. Cap each
  family's share of the final corpus.
- **Remove near-duplicates**, not just exact ones, and leave the system prompt out of the
  comparison. A long shared system prompt makes every row look like a duplicate.
- **Split after grouping duplicates.** If two versions of one log line land on both sides of the
  split, the evaluation measures memory.
- **More of the same saturates.** Once the model has a pattern, hundreds more examples of it add
  little. New situations help more.
- **Include the negative cases.** If every example calls a tool, the model learns to always call a
  tool. Include questions to answer directly, and requests to refuse.
- **Train on what you will serve.** The system prompt, tool schemas and chat template in the
  training data should be the ones used in production, byte for byte. Changing a tool description
  later is a change to the training data too.
- **Pseudonymise consistently.** The same real address must always become the same fake one, or you
  destroy the relationships the model is supposed to learn. Then check for leaks separately;
  replacement alone is not proof.

## LoRA settings

| Setting | Default | Why |
| --- | --- | --- |
| Target modules | all seven: `q k v o gate up down` | Adapters on attention alone do clearly worse, even with the same number of parameters ([LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)). |
| Rank | 16 to 32 | Enough for datasets of a few thousand rows. More rank also makes it easier to forget what the base model knew. |
| Learning rate | `1.5e-4`, cosine | LoRA wants roughly ten times the rate used for full fine-tuning. |
| Loss | assistant tokens only | Otherwise the model also learns to write the user's half of the conversation. |
| Chat template | the tokenizer's own | A hand-written prompt format works in the notebook and fails on the server. |
| Packing | off | Packed batches with a very large vocabulary need several times the memory in the loss. |

Things that fail quietly:

- **`device_map="auto"` with 4-bit weights** can place layers on the CPU when memory is tight. Pin
  the model to one GPU so that it fails loudly instead.
- **Training and evaluating on the same GPU at the same time** slows both down badly, most of all
  on machines where CPU and GPU share memory.
- **Highly parallel downloads** of a large model can exhaust memory on those same machines. Use
  `--max-workers`.
- **Missing optimised kernels.** Some hybrid architectures fall back to a slow pure-Python path when
  an optional kernel package is not installed. If a step takes minutes, look for that warning first.

## Evaluation

- **Training loss does not tell you which adapter is better.** Lower loss with the same score is
  common.
- **Sample each prompt several times.** One sample measures luck. ArtiFish takes five.
- **Compare on the same prompts.** ArtiFish bootstraps the per-prompt *difference* between two
  models, which detects much smaller changes than comparing two averages.
- **Expect noise.** With a few dozen prompts, an uplift of a few points is usually not
  distinguishable from zero. The gate says "inconclusive" rather than guessing; the remedy is more
  prompts, not more optimism.
- **Give the model room.** A reasoning model that hits its token limit looks like a worse model.
  ArtiFish reports truncation separately.
- **Use a judge for meaning and checks for facts.** Pattern checks miss good answers that are worded
  differently. A judge should be a different model from the one it grades.
- **Read the individual results.** One category can regress while the average goes up.
- **For anything multi-step, ask whether it works every time.** `artifish eval reliability` reports
  pass^k, the chance that *k* attempts in a row all succeed. A task that passes 80% of the time
  succeeds five times in a row only about a third of the time.

## Promotion

Promote an adapter only when it beats the one in use by a margin you chose in advance, the interval
excludes zero, and no category got worse. Keep the base model and adapter separate when you serve
them: rolling back is then a name change instead of a redeployment.
