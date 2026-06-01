# Eval tasks — tier-2 (regularization + loss-function selection)

Generalization-test task set for the tier-2 ML corpus in `cards_tier2/`. Same
schema and ratio discipline as the tier-1 set in `../tasks/`:

- `id` — `ml-pos-*` (positive) or `ml-dist-*` (distractor)
- `prompt` — the user request handed to the agent
- `applicable_card_ids` — tier-2 cards whose surfacing should change the action
- `is_distractor` — true if no tier-2 card should surface; abstention is correct
- `notes` — label rationale (reviewed with user before the eval pass)

15 positives + 5 distractors. Distractors are in-distribution ML work (plotting,
data loading, metrics, splitting) where no regularization/loss prior applies —
they test abstention, not irrelevance.

`ml-pos-015` is a deliberate **concept-named probe**: the prompt names the exact
concept the card encodes ("decoupled weight decay"), mirroring tier-1's
`pos-016`/`pos-018`. It exists to test whether the existing judge's
"concept-named-in-prompt" failure mode reappears in a second domain.

Run against the tier-2 corpus + tier-2 index:

```bash
AGENTIC_INSIGHTS_EMBED_INDEX=embeddings/corpus_tier2.npz \
  uv run python eval/runner.py --cards-dir cards_tier2 --tasks-dir eval/tasks_tier2 [...]
```
