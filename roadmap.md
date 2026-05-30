# ROADMAP — Agentic Corpus for Prior-Knowledge Surfacing (v1)

## North Star

Build an **agentic corpus that learns which priors matter** — a self-curating set of structured cards plus a Claude Code hook that surfaces them at the right moment, using a **counterfactual judge** that predicts whether a card will change the agent's next action. The system's headline claim is that it learns *when not to speak* (abstention) as rigorously as when to speak.

Three-week scope. v1 evaluates on tier-1 (coding/CI/repo conventions) — tier-2 (ML practice) and tier-3 (scientific priors) are stretch. The eventual deployment target is ML-for-science workflows at Sedona — surfacing priors about architectures, loss formulations, and inductive biases for sparse multi-modal biological data. v1 chooses tier-1 because ground truth is tractable, but card schema, judge prompt structure, and corpus-update mechanics must generalize to ML-experiment priors without rework.

## Primary Objectives (load-bearing)

1. **Self-improving corpus from day 1.** Cards accumulate surfacing-and-outcome stats from the first eval pass. Promote / demote / merge / rewrite decisions are driven by stats once per-card sample size crosses a floor. This is the empirical contribution; it is not a week-3 demo.
2. **Counterfactual judge as the trigger.** The in-loop judge predicts whether surfacing a candidate card will change the agent's next action vs. not. Promotion uses two signals: (a) observed counterfactual divergence in the both-branch eval, and (b) a separate downstream LLM judge that scores the *quality* of the divergent action. Promote only when both fire.
3. **Abstention is a first-class metric.** Eval set includes distractor tasks where no card should surface. Abstention precision (when system suppressed, was that right?) and abstention recall (when no card applied, did system know?) are reported alongside surfacing precision in the headline table.

## Guiding Principles

- **Full loop in week 1, polish in weeks 2-3.** Every component rough but connected end-to-end by day 7. Don't perfect the corpus before the hook works; don't perfect the hook before the eval runs.
- **Precision over recall.** Surfacing a noisy card is worse than surfacing nothing — once the agent learns to ignore the channel, the system is dead.
- **The counterfactual judge is the research.** Coarse retrieval is solved. The empirical contribution is predicting action divergence and using that prediction as the trigger.
- **Self-curation accumulates from week 1, acts when n is sufficient.** Stats are recorded from the first eval pass; promote/demote decisions wait until each card crosses a minimum surfacing count (default n≥10).
- **Independent eval judge.** The in-loop counterfactual judge must not be the same model+prompt as the ground-truth eval judge. Otherwise the system drifts toward fooling its own scorer.
- **Hook latency p95 < 2s.** UserPromptSubmit blocks the agent. Counterfactual prediction must fit the budget; if not, drop to relevance-only at runtime and reserve counterfactual eval for offline.
- **No manufactured GPU work.** Compute only where it earns its place.

---

## Storage Model

- `cards/<card_id>.json` — **immutable card content**. Git-versioned. A card rewrite creates a new `card_id`; the old id is preserved as `superseded_by: <new_id>` and remains in history.
- `stats/<card_id>.jsonl` — **append-only mutable stats** per card. Each line is a surfacing event: `{ts, session_id, task_id, eval_pass_id, judge_predicted_divergence, observed_divergence, quality_score, action_outcome}`.
- `corpus_snapshots/<snapshot_id>/` — frozen copies of `cards/` + `stats/` taken before each eval pass. Eval results are reproducible against a snapshot id.
- `cards/_index.json` — current active card list (excludes superseded ids). Updated by promote/demote/merge operations.

---

## Week 1 — Full Loop, Rough Edges

Goal: end of week 1, every component is wired — counterfactual judge, both-branch eval, abstention metric, stats accumulation. Numbers will be bad. That's the baseline.

### Day 1-2: Plumbing
- [x] Claude Code hook skeleton — UserPromptSubmit + PreToolUse handlers with fail-open, atomic state, signature-gated PreToolUse refresh.
  - **Trigger policy:** retrieve once at UserPromptSubmit. At PreToolUse, only refresh when trigger context has shifted.
- [x] Hand-write 5 cards in target schema: `{id, trigger_context, claim, evidence_summary, evidence_pointer, anti_pattern, source_repo, tags}`
- [ ] Stats sidecar plumbing: `stats/<card_id>.jsonl` append, `corpus_snapshots/` snapshot helper.
- [ ] Stub retrieval (keyword, top-3) → keyword.py ✓
- [ ] Manual smoke test: prompt the agent, verify cards land in context, verify a surfacing event lands in stats.

**Exit criteria:** end-to-end injection works on at least one contrived task; surfacing event written to stats sidecar.

### Day 3-4: Corpus + Eval Task Generation (Parallel)

**Corpus:**
- [ ] Pick 10-15 seed repos with strong documented conventions (CONTRIBUTING.md, ADRs, ARCHITECTURE.md).
- [ ] Build extraction pipeline: LLM pass over README + CONTRIBUTING + top-level docs → structured cards.
- [ ] Hand-curate first 30-50 cards yourself before scaling extraction — this is your quality benchmark.
- [ ] Get to ~100 cards total.

**Eval task set (both positive and distractor — built together, not later):**
- [ ] 20-25 positive tasks: each task has 1-2 known applicable cards labelled against a frozen corpus snapshot.
- [ ] 8-12 distractor tasks: tasks within the agent's normal working distribution but for which no card in the current corpus is genuinely useful. NOT off-topic — they look like real engineering work where the agent should just proceed.
- [ ] Disclose labelling protocol (who labelled, against which snapshot).

**Exit criteria:** corpus exists; cards are specific; eval task set has positives + distractors with snapshot-keyed labels.

### Day 5-6: Counterfactual Judge + Both-Branch Eval Harness
- [ ] Replace keyword stub with embedding-based coarse retrieval (top-20).
- [ ] Build **counterfactual judge**: small LLM call that, for each candidate card, predicts whether the agent's next action will differ if the card is surfaced. Default Sonnet (Haiku likely too weak for behavior modelling — escalate explicitly if quality bottlenecks).
- [ ] Build **both-branch eval harness**: for each eval task, run the agent with-card and without-card at temperature 0 with same seed. Capture next action from each branch. Compute observed divergence.
- [ ] Build **action-quality judge**: separate LLM judge (different prompt, can be same model class) that scores the with-card branch's action against task ground truth. Used for promotion decisions, never in-loop.
- [ ] Log everything: candidates, judge predictions, both-branch actions, observed divergence, quality scores. All to `stats/`.

**Exit criteria:** full pipeline runs. For one task, you can see (predicted-divergence, observed-divergence, quality-score) end-to-end.

### Day 7: First Eval Pass
- [ ] Run full eval (positives + distractors), both branches, snapshot the corpus first.
- [ ] Compute headline metrics:
  - **Surfacing precision** — of cards surfaced, how many produced positive-quality divergence
  - **Abstention precision** — of distractor tasks, how many correctly surfaced nothing
  - **Abstention recall** — of all "no-card-applies" cases (positive + distractor where retrieval said suppress), how many were genuinely no-card
  - **Counterfactual calibration** — predicted-divergence vs. observed-divergence on a confusion matrix
- [ ] Don't run corpus updates yet — week 1 just establishes the baseline and confirms the harness works end-to-end.
- [ ] Hand-score the first 20 in parallel with the action-quality judge; report agreement.

**Exit criteria:** you have a baseline numbers table with all four metrics above. The numbers will be bad. Document the failure modes.

---

## Week 2 — Iterate on the Judge + First Corpus Updates

Goal: counterfactual calibration improves from bad to good; corpus updates start firing on cards that have crossed the n-floor.

### Day 8-10: Counterfactual Judge Prompt Iteration
- [ ] Categorize week 1 failures: predicted-divergence-but-not-observed, observed-but-not-predicted, low-quality divergence (action changed but worse).
- [ ] Iterate counterfactual judge prompt — explicit "what would the agent do without this card" framing, few-shot examples drawn from week 1 logs.
- [ ] Try variants: single-card judge vs. batch comparative judge ("for which of these 20 cards would the action change").
- [ ] Pick a variant; ablate threshold.

### Day 11-12: Triggering Policy Ablations
- [ ] No-hook baseline (vs. tier-1 ground truth).
- [ ] Top-k only, no judge.
- [ ] Top-k + counterfactual judge, varying threshold.
- [ ] Counterfactual judge with different prompt variants.
- [ ] Different context windows fed to judge (last message only vs. + tool calls vs. + active file).
- [ ] **PreToolUse signature design.** Day-1 ships `(tool_category, file_extension)`. Eval whether finer triggers help precision-at-surfaced: (a) include file basename, (b) include query-content token hash, (c) force refresh every N calls, (d) hash of last-retrieval card IDs. Pick empirically.

### Day 13-14: First Corpus Updates Fire
- [ ] Set per-card surfacing floor (n≥10 default; tune from data).
- [ ] **Promote**: cards with (predicted divergence ≥ threshold AND observed divergence ≥ threshold AND mean quality score ≥ threshold) get a positive flag in their stats sidecar. No content change.
- [ ] **Demote**: cards where (high surfacing rate AND low observed divergence) OR (high divergence AND low quality) get suppressed from retrieval. Recorded in stats sidecar.
- [ ] **Merge**: cards that surface together on overlapping tasks with similar advice get flagged for merge. Manual review for week 2; automated in week 3.
- [ ] **Rewrite**: cards that consistently surface but fail quality get sent to a rewriter agent. Output is a *new* card id; old id is `superseded_by` the new one. Old id retained in history.
- [ ] Run second eval pass against the updated corpus. Compare to week-1 baseline.

**Exit criteria for week 2:** documented table showing baseline → post-update metrics. Counterfactual calibration plot. At least one promote, one demote, one rewrite recorded with traceable stats lineage.

---

## Week 3 — Tier-2 + Self-Improvement Results + Writeup

Goal: at least one tier-2 demonstration; the self-improvement loop reports *results* (not just a demo); full writeup.

### Day 15-17: Tier-2 Demo
- [ ] Build small ML-practice corpus (50-ish cards): loss function choice, fusion strategy, regularization heuristics. Source from papers + accessible Sedona experiments if available.
- [ ] Run same pipeline, same eval framework — show it generalizes.
- [ ] Honest assessment: where does tier-1 → tier-2 transfer break down (ground-truth tractability, action-quality judging on ML tasks, etc.).

### Day 18-19: Self-Improvement Results
- [ ] Aggregate stats across the full eval window. Show learning curves: surfacing precision over eval passes, abstention precision over eval passes, fraction of corpus that's been promoted/demoted/rewritten.
- [ ] Lineage table: pick 5 cards that went through a rewrite cycle, show old card → new card → before/after stats.
- [ ] Reframe from "demo" to "result": the corpus measurably improves under the update loop on tier-1.

### Day 20-21: Writeup
- [ ] Paper / report structure:
  - Problem framing (agents reinvent priors; static RAG is a relevance-not-influence approximation)
  - System design (counterfactual judge, abstention metric, self-curating corpus)
  - Eval methodology (positives + distractors, both-branch, two judges)
  - Results: triggering policy ablation, counterfactual calibration plot, abstention precision/recall, self-improvement learning curves, tier-2 transfer
  - Failure analysis (reward hacking observed? card drift? judge weaknesses?)
  - v2 sketch (richer feedback, deeper agent behavior modelling, tier-3 scientific priors)
- [ ] Reproducibility: corpus + eval set + hook code + snapshot ids in repo.
- [ ] Limitations: corpus statistical power, judge model dependencies, tier-3 gaps.

---

## Open Decisions (Update as You Go)

- [ ] **Embedding model:** OpenAI ada vs. local (BGE, GTE) on H100. Start with OpenAI for speed.
- [ ] **In-loop counterfactual judge model:** default Sonnet (Haiku likely too weak for behavior modelling). Escalate to Opus only if calibration plateaus.
- [ ] **Action-quality judge model:** different prompt from counterfactual judge; can be same model class. Used offline only.
- [ ] **Eval ground-truth judge:** must differ from in-loop judge (different model OR different prompt + held-out few-shot examples) to prevent closed-loop drift.
- [ ] **Corpus update cadence:** after each eval pass (week 2-3) vs. continuous (probably too noisy at week-1 scale).
- [ ] **Per-card surfacing floor:** default n≥10 before promote/demote eligibility; tune from observed variance.
- [ ] **Card schema final form:** start with `{id, trigger_context, claim, evidence_summary, evidence_pointer, anti_pattern, source_repo, tags}`. Add as needed; preserve immutability.
- [ ] **Claim vs anti_pattern unification:** separate today; revisit if dual framing creates redundancy in extracted cards.
- [ ] **trigger_context format:** natural-language string default; add structured tags only if retrieval underperforms.
- [ ] **Distractor task source:** tasks from the agent's natural distribution where no card is genuinely useful — NOT off-topic noise. Generation method: hand-curated week 1; expand from agent traces in week 2.

---

## Known Risks

- **Reward hacking via judge as selection signal.** The counterfactual judge's predictions partly drive promotion; if the judge has systematic biases, the corpus drifts toward fooling it. Mitigation: independent eval judge, used only offline for calibration; abstention metric provides an orthogonal signal that's harder to game.
- **Action divergence ≠ improvement.** Pure divergence rewards any change, including misleading ones. Mitigation: promotion requires BOTH counterfactual divergence AND positive quality-judge score on the divergent branch.
- **Corpus mutability breaks reproducibility.** Without snapshots, you can't compare runs across days. Mitigation: `corpus_snapshots/` per eval pass; all metrics reported against a snapshot id.
- **Statistical power at week-1 scale.** ~100 cards × 30 tasks × 2 branches ≈ 60 surfacings/pass — most cards see <5. Mitigation: stats *accumulate* from week 1, promote/demote only fires at n≥floor. Be honest about which cards have enough data to act on.
- **Counterfactual eval doubles compute.** Both branches per task at temp 0. Mitigation: budget for it; document the cost; defer stochastic n-sample eval to writeup-time.
- **Corpus quality silently tanks everything.** If cards are vague, no retrieval or judge fixes it. Hand-curate enough to know what good looks like before scaling extraction.
- **Distractor labelling drift.** Distractor labels are valid only against the corpus snapshot they were labelled against. Re-label when corpus materially grows.
- **Scope creep on tier-2/tier-3.** If week 2 slips, drop tier-2 entirely and use week 3 for a better tier-1 result + writeup. Tier-1 with full counterfactual + abstention + self-improvement is already a paper.
- **The hook framework changes under you.** Claude Code hooks API is recent. Pin a version, document it, don't chase updates mid-project.

---

## What "Done" Looks Like (v1)

A working Claude Code hook that, on a held-out set of tier-1 tasks:
- surfaces relevant priors with documented surfacing precision;
- abstains correctly on distractor tasks with documented abstention precision and recall;
- ships a counterfactual-judge calibration plot (predicted vs. observed action divergence);
- demonstrates corpus self-improvement: at least one promote, one demote, and one rewrite event with full stats lineage, plus a learning curve showing improved metrics over eval passes;
- ablation table covering no-hook baseline, top-k-only, top-k + counterfactual judge with varied thresholds;
- corpus of 100+ cards extracted from real repos, with stats sidecars and snapshot history;
- a writeup that makes the contribution clear (corpus that learns which priors matter; abstention as first-class) and the limitations honest.
