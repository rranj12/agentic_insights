# Eval tasks — tier-3 (single-cell multi-modal integration)

Tier-3 task set for the scientific-prior corpus in `cards_tier3/` (11 cards
extracted from bioRxiv method/benchmark papers via Paperclip). Same schema and
ratio discipline as tier-1 (`../tasks/`) and tier-2 (`../tasks_tier2/`):

- `id` — `sc-pos-*` (positive) or `sc-dist-*` (distractor)
- `prompt` — the user request handed to the agent
- `applicable_card_ids` — tier-3 cards whose surfacing should change the action
- `is_distractor` — true if no tier-3 card should surface; abstention is correct
- `notes` — label rationale

12 positives + 5 distractors. Distractors are in-distribution single-cell work
(UMAP plotting, 10x IO, QC filtering, Seurat→AnnData conversion, Wilcoxon DE on
raw counts) where no integration/alignment/evaluation prior applies — they test
abstention, not topic-irrelevance.

`sc-pos-012` is a deliberate **concept-named probe**: the prompt names the exact
concept the card encodes ("artificial integrations"), mirroring tier-2's
`ml-pos-015` and tier-1's `pos-016`/`pos-018`. It tests whether the frozen
judge's "concept-named-in-prompt" failure mode reappears in a third domain.

Run against the tier-3 corpus + tier-3 index:

```bash
AGENTIC_INSIGHTS_EMBED_INDEX=embeddings/corpus_tier3.npz \
  uv run python eval/runner.py --cards-dir cards_tier3 --tasks-dir eval/tasks_tier3 [--use-judge]
```
