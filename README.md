# agentic-insights

A Claude Code hook that surfaces curated prior-knowledge "cards" into the agent's
context at the moment they matter — so the agent doesn't reinvent a convention or
repeat a known anti-pattern — and, just as importantly, stays silent when no card
would help.

The thesis in one line: *surfacing without a quality bar is noise; the value is in
the abstention.* An in-loop counterfactual judge decides whether a retrieved card
would actually change the agent's next action, and only then surfaces it.

The system is built and evaluated across three corpus tiers from three different
source types:

- **Tier-1** — coding / CI / repo conventions, sourced from high-signal GitHub repos.
- **Tier-2** — ML-practice priors (loss formulations, regularization), sourced from framework docs.
- **Tier-3** — scientific priors (single-cell multi-modal integration), sourced from full-text papers.

The judge prompt is **frozen across all three tiers** — the design generalizes, it
isn't hand-tuned per domain. The eventual deployment target is ML-for-science
workflows: surfacing priors about architectures, loss formulations, and inductive
biases for sparse multi-modal biological data.

See **`DEMO.md`** for a 5-minute live walkthrough and **`roadmap.md`** for the
tiered scope, objectives, and milestones.

## Architecture

Three components:

1. **Corpus** (`cards/`, `cards_tier2/`, `cards_tier3/`) — structured cards extracted from curated sources. Schema in `src/agentic_insights/schema.py`. Candidates live in `cards_*_staging/` and only ship after source verification.
2. **Hook** (`src/agentic_insights/hook/`) — `UserPromptSubmit` and `PreToolUse` handlers that inject relevant cards into context, fail-open.
3. **Retrieval + judge** (`src/agentic_insights/retrieval/` + `judge/`) — embedding-based coarse top-k, then an LLM counterfactual judge that keeps only cards predicted to change the next action.

A propose-only **self-improvement loop** (`src/agentic_insights/loop/`) reads
accumulated eval stats and proposes promote / demote / rewrite / merge decisions
for human review, against a distinct-task floor.

## Setup

```bash
uv sync
cp .env.example .env  # fill in API keys
```

## Layout

```
cards/  cards_tier2/  cards_tier3/   # the corpus (one JSON per card, by tier)
cards_*_staging/                     # unverified candidates, not shipped
src/agentic_insights/
  schema.py                          # Card dataclass, JSON load/save
  retrieval/                         # keyword (stub) + embedding (v1)
  judge/                             # in-loop counterfactual relevance judge
  hook/                              # Claude Code hook entrypoints
  loop/                              # propose-only corpus curator
  stats.py  snapshots.py             # append-only stats sidecars + corpus snapshots
  logging.py                         # structured JSONL traces
eval/
  tasks/  tasks_tier2/  tasks_tier3/ # positive + distractor task sets per tier
  runner.py                          # both-branch (hook-on/off) eval harness
  results/                           # scored eval passes (snapshot-keyed)
scripts/
  extract_cards.py                   # LLM-driven card extraction
  verify_cards.py                    # source verification before staging → cards
  run_self_improvement.py            # the curator
  demo.py  demo_session.py           # scored demo + live-session replay
corpus_snapshots/                    # frozen corpus per eval pass (reproducibility)
```

## Design constraints

- **Hook latency p95 < 2s.** `UserPromptSubmit` blocks the agent — measured end-to-end from day 1.
- **Precision over recall.** A noisy surfacing trains the agent to ignore the channel.
- **Card schema generalizes to ML-experiment priors.** Don't bake coding-specific assumptions into the data model.
