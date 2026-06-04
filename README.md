# agentic-insights

CUE surfaces curated prior-knowledge "cards" into the agent's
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


## Architecture

Three components:

1. **Corpus** (`cards/`, `cards_tier2/`, `cards_tier3/`) — structured cards extracted from curated sources. Schema in `src/agentic_insights/schema.py`. Candidates live in `cards_*_staging/` and only ship after source verification.
2. **Hook** (`src/agentic_insights/hook/`) — `UserPromptSubmit` and `PreToolUse` handlers that inject relevant cards into context, fail-open.
3. **Retrieval + judge** (`src/agentic_insights/retrieval/` + `judge/`) — embedding-based coarse top-k, then an LLM counterfactual judge that keeps only cards predicted to change the next action.

A propose-only **self-improvement loop** (`src/agentic_insights/loop/`) reads
accumulated eval stats and proposes promote / demote / rewrite / merge decisions
for human review, against a distinct-task floor.

## How it works

**Card schema.** Each card is a JSON object — `{id, trigger_context, claim,
evidence_summary, evidence_pointer, anti_pattern, source, tags}`. `evidence_pointer`
anchors the claim to a concrete source location (a repo `file#Lstart-Lend`, a doc
section, or a paper passage). Tier-3 cards carry paper provenance that
`verify_cards.py` re-greps and re-anchors before a card can leave staging — this
catches the two extraction failure modes the project tracks: *factual drift* (the
card no longer matches the source) and *house-style laundering* (a one-repo
convention dressed up as a universal rule).

**Surfacing pipeline (runtime).**
1. Embedding retrieval returns the top-k candidates (k=3) for the current context.
2. The in-loop **counterfactual judge** scores each candidate 0–1 on whether
   surfacing it would change the agent's *next action*, and drops everything below
   threshold 0.5. This is the step that produces abstention: retrieval always
   returns its top-k; the judge is what decides to stay silent. The score
   distribution is bimodal (cards land mostly ≤0.2 or ≥0.8), so it's a clean
   keep/drop decision rather than threshold-fiddling.
3. Survivors are formatted into a compact card block and injected by the hook.

**Trigger policy.** Retrieve once at `UserPromptSubmit`; at `PreToolUse`, re-judge
only when a signature over the pending action `(tool, target)` has shifted — so an
action-time card (e.g. *about to write* `internal/crawler/fanout.go`) can surface
from the pending action itself, without re-judging every tool call. The hook
**fails open**: any error (missing key, judge timeout) injects nothing and never
blocks the session, keeping it within the p95 < 2s budget.

**Evaluation (offline, both-branch counterfactual).** For each task the harness
runs the agent twice at temperature 0 — once with no cards, once with the surfaced
block — and an **independent divergence judge** scores how far the action moved.
A separate **quality judge** scores the with-card action against ground truth;
promotion in the self-improvement loop requires *both* divergence and positive
quality, so pure (possibly misleading) change can't earn a promote. The three
judges are deliberately kept on different model classes/prompts from each other and
from the in-loop judge, so the system can't optimize against its own scorer:

| Role | Model |
|---|---|
| Agent under test | Sonnet 4.5 |
| In-loop counterfactual judge | Sonnet 4.5 (threshold 0.5) |
| Divergence judge (offline) | Opus 4.7 |
| Action-quality judge (offline) | Sonnet 4.6 |

Headline metrics: **abstention precision** (when it stayed silent, was that
right?), **abstention recall** (of all no-card-applies cases, how many did it
catch?), and **divergence separation** (positive vs. distractor tasks).

## Results

Corpus and authored task bank at submission (78 shipped cards across three tiers,
plus 8 verified-but-staged tier-3 candidates):

| Tier | Source type | Cards | Task bank (pos / dist) |
|---|---|---|---|
| 1 — coding / repo conventions | GitHub repos | 49 | 209 / 10 |
| 2 — ML practice | framework docs | 18 | 54 / 5 |
| 3 — single-cell multi-modal | full-text papers | 11 | 47 / 5 |

Scored both-branch passes (baseline = cards always injected, no judge; judge =
filtered at threshold 0.5). Numbers are pulled verbatim from the committed
`summary.json` blocks — see `eval/results/abstention_summary.md`:

| Tier | Pass | Abstention P / R | Mean div. (positive) | Mean div. (distractor) |
|---|---|---|---|---|
| 1 | baseline → judge | 0.00 / 0.00 → **0.90 / 0.90** | 0.608 → 0.614 | 0.05 → 0.065 |
| 2 | baseline → judge | 0.00 / 0.00 → **1.00 / 1.00** | 0.393 → 0.537 | 0.21 → **0.00** |
| 3 | baseline → judge | 0.00 / 0.00 → **1.00 / 1.00** | 0.742 → 0.729 | 0.24 → 0.09 |

The judge turns "always inject the top-3" (abstention 0) into 0.90–1.00 abstention
**while preserving or raising positive divergence** and pushing distractor
divergence toward zero — across all three tiers, with the judge prompt frozen. The
generalization lever that mattered was **corpus curation** (dropping priors a
frontier model already nails), not per-domain judge tuning. Known open item: the
in-loop judge under-predicts one load-bearing tier-1 card (`lm-eval-yaml-include`,
calibration gap 0.85), tracked but not yet closed.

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

## Attribution

This project was designed, built, and evaluated solo. Claude Code (Anthropic's CLI) was used as a coding assistant throughout, and the Paperclip CLI was used for full-text paper extraction in the tier-3 corpus.
