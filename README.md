# agentic-insights

Claude Code hook that surfaces curated prior-knowledge cards into agent context at the right moment, so the agent doesn't reinvent conventions or repeat known anti-patterns.

v1 evaluates on tier-1 (coding/CI/repo conventions). The eventual target is ML-for-science workflows at Sedona — surfacing priors about architectures, loss formulations, and inductive biases for sparse multi-modal biological data.

See `roadmap.md` for sequencing and milestones.

## Architecture

Three components:

1. **Corpus** (`cards/`) — structured cards extracted from curated high-signal repos. Schema in `src/agentic_insights/schema.py`.
2. **Hook** (`src/agentic_insights/hook/`) — Claude Code hooks for `UserPromptSubmit` and `PreToolUse` that inject relevant cards into context.
3. **Retrieval pipeline** (`src/agentic_insights/retrieval/` + `src/agentic_insights/judge/`) — embedding-based coarse top-20, then an LLM relevance judge that filters to cards above threshold.

## Setup

```bash
uv sync
cp .env.example .env  # fill in API keys
```

## Layout

```
cards/                          # the corpus (one JSON per card)
src/agentic_insights/
  schema.py                     # Card dataclass, JSON load/save
  retrieval/                    # keyword (stub) + embedding (v1)
  judge/                        # LLM relevance judge
  hook/                         # Claude Code hook entrypoints
  logging.py                    # structured JSONL traces
eval/
  tasks/                        # tier-1 task set
  runner.py                     # hook-on/hook-off comparison harness
scripts/
  extract_cards.py              # LLM-driven card extraction from repos
  smoke_test.py                 # manual end-to-end check
```

## Design constraints

- **Hook latency p95 < 2s.** UserPromptSubmit blocks the agent — 111measured end-to-end from day 1.
- **Precision over recall.** A noisy surfacing trains the agent to ignore the channel.
- **Card schema generalizes to ML-experiment priors.** Don't bake coding-specific assumptions into the data model.
