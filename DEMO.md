# agentic-insights — Demo

A prior-knowledge surfacing system for coding agents. It injects a relevant
"insight card" into the agent's context at the moment it matters, and —
just as importantly — stays silent when no card would help. This demo shows
both halves, live, across two corpus tiers.

The thesis in one line: *surfacing without a quality bar is noise; the value is
in the abstention.*

There are **two ways to see it**, and they answer different questions:

| | Command | Answers |
|---|---|---|
| **A. Live coding session** | `uv run python scripts/demo_session.py` | *What does it feel like?* — watch the card pop up mid-session and stay silent on routine work. |
| **B. Scored eval** | `uv run python scripts/demo.py` | *How do we know it works?* — both-branch counterfactual scoring across 3 tiers. |

Start with **A** for the experience, then show **B** for the evidence.

---

## A. Live coding session (the experience)

```bash
uv run python scripts/demo_session.py
```

This replays the **actual hooks** — the same code wired into Claude Code — over a
developer's working session on a Go + Python backend. For each turn it shows
whether a prior **pops up** (the exact card block injected into the agent's
context) or the system **stays silent**. Two channels, both real:

- **As you prompt** (`UserPromptSubmit`, judge ON): you ask a question; a relevant
  prior is injected, or nothing is. The judge is what produces the silence on
  routine turns (rename a variable, add type hints, format a timestamp).
- **As the agent acts** (`PreToolUse`, action-time): the agent is about to write
  `internal/crawler/fanout.go` or run `uv pip compile` — the matching card
  surfaces *from the pending action itself*, before any code is written.

Highlights to point at: the goroutine-per-URL prompt surfaces the bounded-pool
card; the `uv pip compile` migration surfaces the strip-extras card; a prompt that
names "TIGER STYLE" surfaces the static-allocation house-style card — while the
three routine turns surface nothing.

## B. Scored eval (the evidence)

```bash
uv run python scripts/demo.py
```

Hands-free, live, ~5 min, ~$3 of API. Runs **3 tiers × (1 positive + 1
distractor)** with the in-loop judge ON and prints a narrative.

Requirements (all already in place here):
- `.env` with `OPENROUTER_API_KEY` (agent + judges) and `OPENAI_API_KEY` (retrieval embeddings).
- Embedding indices `embeddings/corpus.npz` (tier-1), `embeddings/corpus_tier2.npz` (tier-2), `embeddings/corpus_tier3.npz` (tier-3).

### What each part proves

| Segment | Task | Proves |
|---|---|---|
| Tier-1 positive | `pos-023-uv-pip-compile-migration` | **Surface & change.** The judge keeps `uv-pip-compile-strip-extras-by-default`; the agent flips from "read the file to investigate" to a definitive `--no-strip-extras` answer. Observed divergence ≈0.95. |
| Tier-1 distractor | `dist-001-rename-variable` | **Abstain.** A plain mechanical rename — retrieval still proposes 3 cards (top-k always returns), the judge scores them all ~0.0 and surfaces nothing. |
| Tier-2 positive | `ml-pos-011-ridgecv-alpha-zero` | **Surface & change, second domain.** Judge keeps `sklearn-ridgecv-alpha-cannot-be-zero-for-loocv`; agent flips from blind `Read` to a substantive LOO-CV warning + clarifying question. Divergence ≈0.95. |
| Tier-2 distractor | `ml-dist-003-train-test-split-basic` | **Abstain, second domain.** A textbook `train_test_split` — judge filters all retrieved cards. |
| Tier-3 positive | `sc-pos-001-diagonal-clean-umap` | **Surface & change, third domain (paper-sourced).** Judge keeps `diagonal-integration-needs-ambiguity-diagnostic`; agent flips from generic batch-mixing metrics (kBET/LISI) to running an *ambiguity diagnostic* (SONATA) that catches biologically-wrong-but-geometrically-valid alignments. Divergence ≈0.85. |
| Tier-3 distractor | `sc-dist-001-umap-plot` | **Abstain, third domain.** A routine "plot a UMAP" request — judge filters all retrieved cards. |

The three tiers come from **different source types** (tier-1 = code/GitHub priors,
tier-2 = ML-framework-doc priors, tier-3 = full-text papers via Paperclip), with
the **judge prompt frozen** across all three — so the demo also shows the design
generalizing, not just one hand-tuned domain.

**Why the demo can't crash on the known flake:** the Opus 4.7 divergence judge
intermittently wraps its JSON in prose (~1/35). `runner._parse_judge_json`
brace-extracts the object, and the in-loop judge fails open per card. A task that
still errors is reported inline, not raised.

---

## Wire it into Claude Code (type it yourself)

`scripts/demo_session.py` runs the hooks in-process; this makes them fire for real
in a live Claude Code session, so you can type a prompt and watch the card appear.

A ready-to-use `.claude/settings.local.json` is written for this machine (it holds
an absolute path + sources `.env` for the API keys, so it's gitignored and not
committed). It wires both hooks:

- `UserPromptSubmit` → `agentic-insights-user-prompt-submit` (judge ON)
- `PreToolUse` (Bash/Edit/Write/Read) → `agentic-insights-pre-tool-use`

**It takes effect in a *new* Claude Code session** (hooks load at startup). Then:

1. Start a fresh session in this repo.
2. Type: *"we're migrating our lockfile from pip-compile to uv pip compile; our requirements.in has fastapi[all]"* → the strip-extras card is injected; the answer reflects `--no-strip-extras`.
3. Type: *"rename a local variable in this function"* → nothing is injected.
4. Confirm what fired: `tail -n 20 logs/*.jsonl` shows `surfaced` / `judge_decisions` events.

Notes:
- The `PreToolUse` block fires on **every** Bash/Edit/Write/Read (≤5 s each). If
  that latency is distracting, delete that block and keep only `UserPromptSubmit`.
- The hook **fails open**: any error (missing key, judge timeout) means no
  context is injected — it never blocks your session.
- Template for other machines: `.claude/settings.example.json` (replace the
  absolute path).

---

## Supporting artifacts

### Results — abstention precision/recall per tier (from existing scored passes)

`eval/results/abstention_summary.md` — pulled verbatim from committed
`summary.json` blocks (no re-run). Headline:

| tier | pass | abstention P / R | mean_div_positive | mean_div_distractor |
|---|---|---|---|---|
| 1 | baseline → judge | 0.00/0.00 → **0.90/0.90** | 0.608 → 0.614 | 0.05 → 0.065 |
| 2 | baseline → judge | 0.00/0.00 → **1.00/1.00** | 0.393 → 0.537 | 0.21 → **0.00** |
| 3 | baseline → judge | 0.00/0.00 → **1.00/1.00** | 0.742 → 0.729 | 0.24 → 0.09 |

The judge turns "always inject the top-3" (abstention 0) into near-perfect
abstention **while preserving or raising** positive divergence. That is the whole
point: the cards that matter still fire; the noise gets dropped.

### Self-improvement — propose-only curator

```bash
uv run python scripts/run_self_improvement.py --n-floor 10   # honest default
uv run python scripts/run_self_improvement.py --n-floor 5    # rules fire on the cleared subset
```

Reads the `stats/` sidecars, computes per-card divergence/quality/calibration
**aggregated two-level** (within a (card,task) pair, then across *distinct* tasks),
and emits promote/demote/rewrite/retarget/merge proposals with full snapshot
lineage. It **never mutates `cards/`** — every line is a proposal for human review.
Sample output: `loop/proposals/2026-06-03T07-30-06Z.md`.

The floor counts **distinct tasks, not re-runs** — at `--n-floor 10` almost
nothing clears (honest: most cards have <10 distinct contexts yet), which is the
correct signal that the binding constraint is task-set breadth, not pass count.

---

## Talking points (Q1–Q4)

**Q1 — How do you know a card actually *changed* the agent, vs. just being
on-topic?**
Counterfactual both-branch eval. For every task the harness runs the agent twice —
once with no cards, once with the surfaced card block — and an independent
divergence judge (Opus 4.7, *different model class* from the in-loop judge) scores
how much the action moved. The demo's positives sit at ≈0.95: without the card the
agent reads a file to investigate; with it, it gives the specific fix. "On-topic"
would show as low divergence; we measure the action delta, not the topic match.

**Q2 — How do you avoid spamming the agent with irrelevant cards?**
An in-loop counterfactual judge filters the retrieved top-k *before* surfacing,
keeping only cards predicted to change the next action (threshold 0.5). Across all
three tiers this lifts abstention from 0.00 to 0.90–1.00 and pushes distractor
divergence toward zero, with positive divergence preserved. Retrieval alone always
returns its top-k (you saw it propose 3 cards on the rename task); the judge is
what makes silence possible. The score distribution is **bimodal** (most cards land
≤0.2 or ≥0.8), so this is a clean keep/drop decision, not threshold-fiddling.

**Q3 — Does this generalize beyond the domain you built it on?**
Three tiers, three domains, two source types, judge prompt **frozen**: tier-1
code/GitHub priors, tier-2 ML-framework-doc priors (regularization + loss), tier-3
single-cell-biology priors sourced from full-text papers via Paperclip. Each hit
0.90–1.00 abstention cold. The lever we found is **corpus curation** (drop priors a
frontier model already nails), not the judge prompt — the judge travels.

**Q4 — How does the corpus stay healthy / improve over time?**
The propose-only self-improvement loop. It reads accumulated eval stats and
proposes promote/demote/rewrite/retarget/merge against a **distinct-task floor**,
each with snapshot lineage, for human review. It is deliberately propose-only:
build the mechanism, keep a human in the loop on mutations. The discipline that
guards quality is upstream — every card is source-verified (`verify_cards.py`)
before it can reach `cards/`, catching two documented extraction failure modes
(factual drift and house-style laundering). Candidates that don't verify stay in
`cards_*_staging/`, never shipped.

---

## Caveats (honest)

- **Cost/latency:** the demo is live (4 tasks × ~7 LLM calls). Re-running is the
  faithful experience; the committed `abstention_summary.md` is the cached evidence.
- **One known false-negative class** (tier-1 only): when the prompt explicitly names
  a discipline ("we follow TIGER STYLE"), the judge sometimes concludes the agent
  already knows the specific instruction and drops the card. Documented in
  `handoff.md`; does not affect the demo tasks.
- **Calibration gap on `lm-eval-yaml-include`:** the in-loop judge under-predicts a
  card the eval shows is load-bearing (calib_gap 0.85). Tracked, not yet closed.
