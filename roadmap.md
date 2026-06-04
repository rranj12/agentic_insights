# ROADMAP — Agentic Corpus for Prior-Knowledge Surfacing (v1)

## North Star

Build an **agentic corpus that learns which priors matter** — a self-curating set of structured cards plus a Claude Code hook that surfaces them at the right moment, using a **counterfactual judge** that predicts whether a card will change the agent's next action. The system's headline claim is that it learns *when not to speak* (abstention) as rigorously as when to speak.

The eventual deployment target is ML-for-science workflows — surfacing priors about architectures, loss formulations, and inductive biases for sparse multi-modal biological data. The work is structured as three corpus **tiers** of increasing distance from the starting domain. Tier-1 is chosen first because ground truth is tractable, but card schema, judge prompt structure, and corpus-update mechanics must generalize to ML-experiment priors without rework — and the tiers are the test of that.

## Primary Objectives (load-bearing)

1. **Self-improving corpus.** Cards accumulate surfacing-and-outcome stats from the first eval pass. Promote / demote / merge / rewrite decisions are driven by stats once per-card sample size crosses a floor. This is the empirical contribution; it is not a closing demo.
2. **Counterfactual judge as the trigger.** The in-loop judge predicts whether surfacing a candidate card will change the agent's next action vs. not. Promotion uses two signals: (a) observed counterfactual divergence in the both-branch eval, and (b) a separate downstream LLM judge that scores the *quality* of the divergent action. Promote only when both fire.
3. **Abstention is a first-class metric.** Eval set includes distractor tasks where no card should surface. Abstention precision (when system suppressed, was that right?) and abstention recall (when no card applied, did system know?) are reported alongside surfacing precision in the headline table.

## Guiding Principles

- **Full loop first, polish second.** Every component rough but connected end-to-end before any one is perfected. Don't perfect the corpus before the hook works; don't perfect the hook before the eval runs.
- **Precision over recall.** Surfacing a noisy card is worse than surfacing nothing — once the agent learns to ignore the channel, the system is dead.
- **The counterfactual judge is the research.** Coarse retrieval is solved. The empirical contribution is predicting action divergence and using that prediction as the trigger.
- **Self-curation accumulates early, acts when n is sufficient.** Stats are recorded from the first eval pass; promote/demote decisions wait until each card crosses a minimum *distinct-task* count (default n≥10).
- **Independent eval judge.** The in-loop counterfactual judge must not be the same model+prompt as the ground-truth eval judge. Otherwise the system drifts toward fooling its own scorer.
- **Hook latency p95 < 2s.** `UserPromptSubmit` blocks the agent. Counterfactual prediction must fit the budget; if not, drop to relevance-only at runtime and reserve counterfactual eval for offline.
- **No manufactured GPU work.** Compute only where it earns its place.

---

## Storage Model

- `cards/<card_id>.json` — **immutable card content**. Git-versioned. A card rewrite creates a new `card_id`; the old id is preserved as `superseded_by: <new_id>` and remains in history. Tiers live in `cards/`, `cards_tier2/`, `cards_tier3/`.
- `cards_*_staging/` — candidates that have not yet passed source verification. Never shipped.
- `stats/<card_id>.jsonl` — **append-only mutable stats** per card. Each line is a surfacing event: `{ts, session_id, task_id, eval_pass_id, judge_predicted_divergence, observed_divergence, quality_score, action_outcome}`.
- `corpus_snapshots/<snapshot_id>/` — frozen copies of `cards/` + `stats/` taken before each eval pass. Eval results are reproducible against a snapshot id.

---

## Tier 1 — Coding / CI / Repo Conventions

The base tier: priors sourced from high-signal GitHub repos (TIGER STYLE, uv, lm-evaluation-harness, nanoGPT, sklearn conventions, Go concurrency). Chosen first because ground truth is tractable — a convention is either followed or it isn't.

**Scope**
- Claude Code hook: `UserPromptSubmit` + `PreToolUse` handlers with fail-open, atomic state, signature-gated `PreToolUse` refresh. Trigger policy: retrieve once at `UserPromptSubmit`; at `PreToolUse`, refresh only when trigger context has shifted.
- Card schema: `{id, trigger_context, claim, evidence_summary, evidence_pointer, anti_pattern, source_repo, tags}`. Hand-curate the first batch before scaling LLM extraction — that batch is the quality benchmark.
- Embedding-based coarse retrieval (top-k), then the in-loop counterfactual judge.
- Both-branch eval harness: run the agent with-card and without-card at temperature 0, capture each next action, compute observed divergence. Plus a separate offline action-quality judge for promotion decisions, never in-loop.
- Eval task set built positives **and** distractors together: positive tasks with 1–2 known applicable cards labelled against a frozen snapshot; distractor tasks within the agent's normal working distribution where no card is genuinely useful (not off-topic noise). Labelling protocol disclosed (who labelled, against which snapshot).

**Status:** built and evaluated. Corpus of 50+ tier-1 cards; positive + distractor task sets; baseline → judge lifts abstention from 0.00/0.00 to ≈0.90/0.90 while preserving positive divergence.

---

## Tier 2 — ML-Practice Priors

The first generalization test: same pipeline, same eval framework, a new domain (loss formulations, regularization heuristics, optimizer settings) sourced from ML-framework docs rather than repo conventions.

**Scope**
- Build a focused ML-practice corpus (regularization + loss as the controlled slice).
- Run the **frozen** judge and eval framework — no per-domain tuning — to test whether the design travels.
- Honest assessment of where tier-1 → tier-2 transfer strains: ground-truth tractability, action-quality judging on ML tasks.

**Status:** generalization test passed (2026-06-01). The judge generalizes cold (abstention 1.00/1.00 on the slice); the lever that matters is **corpus curation** — dropping priors a frontier model already nails — not the judge prompt. Confirms the design travels to a second domain and source type.

---

## Tier 3 — Scientific Priors (single-cell multi-modal)

The deployment-target tier: priors about integration methods, inductive biases, and evaluation traps in single-cell multi-modal biology, sourced from **full-text papers** (via Paperclip) — a third domain and a second source type.

**Scope**
- Apply the validated tier-2 recipe as a thin slice (≈10–15 hand-curated cards), not a full build.
- New engineering is the **verifier**, not the judge: `verify_cards.py` greps each card's `content.lines` and re-anchors every source pointer, catching the new failure surface (extraction drift against a paper, house-style laundering). Candidates that don't verify stay in `cards_tier3_staging/`.
- Run the frozen baseline-vs-judge eval on the slice's own biology tasks.

**Status:** thin slice done (2026-06-02). 11 paper-sourced cards through the verifier; frozen eval gives ≈1.00/1.00 abstention on the bio task set with positive divergence preserved. Three domains, two source types, every shown card with verified provenance. Working hypothesis under test: method papers are cardable, application/result papers flag as inferred.

---

## Self-Improvement Loop (cross-tier)

The empirical contribution, running across all tiers: a **propose-only** curator.

- Reads the `stats/` sidecars, aggregates per-card divergence / quality / calibration **two-level** (within a (card, task) pair, then across *distinct* tasks).
- Emits promote / demote / rewrite / retarget / merge proposals with full snapshot lineage. **Never mutates `cards/`** — every line is a proposal for human review.
- The floor counts **distinct tasks, not re-runs**. At the honest default (n≥10) almost nothing clears, which is the correct signal that the binding constraint is task-set breadth, not pass count.

---

## Open Decisions (Update as You Go)

- **Embedding model:** OpenAI vs. local (BGE, GTE). Started with OpenAI for speed.
- **In-loop counterfactual judge model:** default Sonnet (Haiku likely too weak for behavior modelling). Escalate only if calibration plateaus.
- **Action-quality judge model:** different prompt from the counterfactual judge; can be same model class. Offline only.
- **Eval ground-truth judge:** must differ from in-loop judge (different model OR different prompt + held-out few-shot) to prevent closed-loop drift.
- **Per-card surfacing floor:** default n≥10 *distinct tasks* before promote/demote eligibility; tune from observed variance.
- **`trigger_context` format:** natural-language string default; add structured tags only if retrieval underperforms.
- **Distractor task source:** tasks from the agent's natural distribution where no card is genuinely useful — not off-topic noise. Hand-curated first, expand from agent traces.

---

## Known Risks

- **Reward hacking via judge as selection signal.** The counterfactual judge's predictions partly drive promotion; if the judge has systematic biases, the corpus drifts toward fooling it. Mitigation: independent eval judge, used only offline for calibration; abstention metric provides an orthogonal signal that's harder to game.
- **Action divergence ≠ improvement.** Pure divergence rewards any change, including misleading ones. Mitigation: promotion requires BOTH counterfactual divergence AND positive quality-judge score on the divergent branch.
- **Corpus mutability breaks reproducibility.** Without snapshots, you can't compare runs across days. Mitigation: `corpus_snapshots/` per eval pass; all metrics reported against a snapshot id.
- **Statistical power at small scale.** Most cards see few distinct tasks. Mitigation: stats *accumulate*, promote/demote only fires at n≥floor. Be honest about which cards have enough data to act on.
- **Counterfactual eval doubles compute.** Both branches per task at temp 0. Mitigation: budget for it; document the cost.
- **Corpus quality silently tanks everything.** If cards are vague, no retrieval or judge fixes it. Hand-curate enough to know what good looks like before scaling extraction; verify provenance before shipping.
- **Distractor labelling drift.** Distractor labels are valid only against the snapshot they were labelled against. Re-label when the corpus materially grows.
- **The hook framework changes under you.** Claude Code hooks API is recent. Pin a version, document it, don't chase updates mid-project.

---

## What "Done" Looks Like (v1)

A working Claude Code hook that, on held-out tasks across the three tiers:
- surfaces relevant priors with documented surfacing precision;
- abstains correctly on distractor tasks with documented abstention precision and recall;
- ships a counterfactual-judge calibration view (predicted vs. observed action divergence);
- demonstrates corpus self-improvement: promote / demote / rewrite proposals with full stats lineage against a distinct-task floor;
- covers an ablation from no-hook baseline through top-k-only to top-k + counterfactual judge;
- corpus extracted from real sources across three tiers, with stats sidecars, snapshot history, and source-verified provenance;
- an honest account of where the design generalizes (judge travels cold) and where the work is (corpus curation, the verifier).
