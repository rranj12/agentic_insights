# Handoff — agentic-insights (state as of 2026-06-03)

Continuing the prior-knowledge surfacing project. Memory directory at `~/.claude/projects/-Users-rishabhranjan-agentic-insights/memory/` — read first.

---

## Demo packaging — DONE (2026-06-03)

Packaged the existing system into a hands-free demo. **No new research** — this
was polish + packaging of what already existed. **Read `DEMO.md` first** for the
run command, what each segment proves, and the Q1–Q4 talking points.

**One command:** `uv run python scripts/demo.py` — live, ~3 min, ~$2. Runs
**2 tiers × (1 positive + 1 distractor)** with the in-loop judge ON and prints a
narrative showing both halves: (a) a card surfaced and **changed the action**
(tier-1 `pos-023` and tier-2 `ml-pos-011`, both ≈0.95 observed divergence), and
(b) the judge **abstained** on a distractor (tier-1 `dist-001`, tier-2
`ml-dist-003`). Verified live this session — reproduced both behaviours cleanly.

**Design notes:**
- `scripts/demo.py` self-spawns one child process per tier (retrieval binds its
  embedding index at import, so the index env must be set before import). It drives
  `run_one_task` directly, NOT the runner's stats-recording loop — so the demo
  **never mutates `stats/` or `cards/`**.
- The 1/35 JSON-parse flake is now guarded: new `runner._parse_judge_json`
  brace-extracts prose-wrapped JSON (the documented Opus-4.7 `dist-003` flake);
  the in-loop judge already fails open per card. 3 new tests in
  `test_eval_runner.py`. **Suite 80 passing** (was 77 + 3). Ruff clean on all
  files I touched.
- Results artifact: `eval/results/abstention_summary.md` — per-tier abstention
  precision/recall + divergence separation, baseline vs judge, pulled verbatim
  from committed `summary.json` blocks (not a re-run).
- Curator captured: `loop/proposals/2026-06-03T07-30-06Z.{json,md}` (floor 5,
  rich proposals) and `…07-30-18Z` (floor 10, all insufficient_data — honest
  default). Propose-only; `cards/` untouched.

### Demo blockers / known-incomplete

- **`git status` is not literally empty.** ~200 untracked files predate this
  session (pos-2xx tier-1 task drafts, `eval/tasks_tier3/sc-pos-0xx`,
  `corpus_snapshots/`, `.gxl/` paperclip sandbox, `.claude/skills/`,
  `eval/results/*-coverage-baseline/`, `_authoring_assignment.json`,
  `_new_tasks_review.md`). These are out of this goal's scope (task-set expansion
  is explicitly out of scope) and were **deliberately left untracked** per
  surgical-changes discipline — I did not author or review them this session.
  This session's commit covers only: the demo (`scripts/demo.py`, `DEMO.md`), the
  JSON-guard (`eval/runner.py` + tests), the results artifact, the curator
  proposals, the named hygiene items (`cards_tier3_staging/`,
  `verification_reports_tier3{,_bridge}/`), and `handoff.md`. The remaining
  untracked debris is a separate cleanup decision for the user.
- 7 pre-existing ruff F541/F401 errors remain in `scripts/build_embeddings.py`,
  `scripts/verify_cards.py`, and three test files — all untouched this session
  (documented in prior handoff sections). Left as-is.

---

## Tier-3 thin slice — DONE, design travels to a third domain (2026-06-02)

Built the tier-3 thin slice (the tier-2 recipe, not a full 50-card build) on **single-cell
multi-modal integration**, sourced from **bioRxiv full-text via Paperclip** — a third
domain AND a second source type (tier-1=code/GitHub, tier-2=framework docs, tier-3=papers).
**Full writeup: `tier3_thinslice_eval.md`.** Read it first if picking up tier-3.

**Shipped:** `cards_tier3/` (11 cards, all `faithful-paraphrase`, 0 inferred shipped),
`embeddings/corpus_tier3.npz` (gitignored), `eval/tasks_tier3/` (12 pos + 5 dist, incl.
concept-named probe `sc-pos-012`), `tests/test_verify_reanchor.py` (6 tests). **Suite 77
passing; ruff clean on new code** (3 pre-existing F541 in verify_cards left untouched).

**The one new engineering piece — paper-source verify + re-anchor in `verify_cards.py`:**
detects the `citations.gxl.ai/papers/<doc_id>#L<n>` pointer scheme → reads `content.lines`
via `paperclip grep -n "." ` (not httpx; `paperclip cat` paginates) → same strict verify
prompt → **`reanchor()` finds the real L-number by longest-overlap match against the
verified quote and rewrites `#L`** (never trusts the model's line number). The httpx path
for tier-1/2 is untouched. Re-anchoring caught real errors (conv1d abstract→methods L12→L18,
semisupervised L13→L54). Also fixed a latent `load_dotenv`-at-module-load env-pollution bug
(same one the handoff records for runner.py) — moved into `main()`.

**Eval (frozen `counterfactual.py`):** baseline `2026-06-02T08-27-16Z__8212662c`, judge
`2026-06-02T08-32-17Z__09f05cfc`.

| Metric | Baseline | **Judge** |
|---|---|---|
| abstention_precision / recall | 0.00 / 0.00 | **1.00 / 1.00** |
| label_overlap_rate | 1.00 | **1.00** (zero false negatives) |
| mean_div_positive | 0.742 | **0.729** (preserved-flat) |
| mean_div_distractor | 0.24 | **0.09** |
| surfacing_precision | 0.576 | 0.534 |

All tier-2 success criteria hold. Bimodal judge-score distribution reproduces (59% ≤0.2,
31% ≥0.8). **Concept-named failure mode does NOT recur** (judge kept the card, div 0.70).

**Three findings the discipline produced (don't let these evaporate):**
1. The tier-3-eval-doc's **UniVI candidate was drift** — paper reports the *opposite* of
   "retrieval near chance" (low FOSCTTM, highest Recall@10). Dropped the bad claim, kept
   the same paper's real prior (partial-pairing anchor-threshold collapse, L128). The
   `map`-output factual-drift signature is real; verification is non-optional.
2. **Curation up front works (the folded-in gate).** Per-card observed divergence: all 11
   cards ≥0.40 — **zero below-bar/frontier-nailed cards**, the inverse of tier-2's over-keep.
   Dropping famous idioms (Multigrate NB-for-counts, scJoint binarize) at curation removed
   the over-keep cases *before* the eval.
3. **The tier-3 failure surface is the VERIFIER, not the judge.** Scientific priors
   generalize a specific empirical result into a prescription; the frozen tier-1/2-calibrated
   verifier flags that as `inferred-beyond-source`. One card (mosaic/MIDAS) couldn't pass as
   *actionable* → dropped, not neutered into a useless paper-summary (12 drafted → 11 shipped).

### Bridge-candidate screen (2026-06-02) — 2nd tier-3 sub-area, candidate-only

Screened 8 PMC-anchored claims (MIL cell→patient + cross-species mouse→human, from a
synthesis doc) through `verify_cards.py` paper-source mode. **Not shipped** — staged in
`cards_tier3_staging/`, reports in `verification_reports_tier3_bridge/`. Split: **6
faithful, 1 inferred ([3] cell-type-aware MIL/AD), 1 unverifiable ([5] OA — Paperclip
"slab service unavailable" on 3 retries, one flaky paper not a PMC-vs-bioRxiv mismatch;
the other 7 PMC papers read fine)**. 0 unsupported. Dup-check of the 6 survivors vs shipped
`cards_tier3/`: **max cosine 0.578 → no duplicates** (genuinely new sub-area). Provenance
discipline held: kept the synthesis's unverified "+20–50%" FIT figure OUT of card [4] (it
passed clean). Re-anchoring moved 4 of 7 readable cards abstract→methods/results.

**This produced the [[project_tier3_method_vs_application]] working hypothesis** (method
papers cardable, application/result papers flag inferred). The [1]/[3] same-technique pair
is the controlled evidence; [3] stayed inferred across general + ROSMAP-scoped +
near-verbatim rewrites, so the scope-rewrite rescue did NOT work — the application framing
itself resists. Hypothesis, not law: confirm with 3–4 more same-technique pairs.

---

## Corpus self-improvement loop — BUILT, propose-only (2026-06-01) — Objective #1 closed

The previously-missing learning loop (promote/demote/merge/rewrite at the n-floor)
now exists. Built **propose-only** per user decision ("build mechanism, defer live
actions"): it reads `stats/`, never mutates `cards/`, and emits a lineage-bearing
proposal report for human review.

**Code:**
- `src/agentic_insights/loop/curator.py` — pure: `stats/*.jsonl` → per-card metrics
  (`mean_div_applicable`, `mean_div_distractor`, `mean_quality`, `mean_calib_gap`,
  partitioned by `extra.labelled_applicable`) → decision rules → `Proposal`s.
  `proposals_to_dict` / `render_markdown` emit the report.
- `scripts/run_self_improvement.py` — driver; `--n-floor` (default 10),
  `--cards-dir` (for merge claim-similarity), `--stats-dir`, `--out-dir`.
  Writes `loop/proposals/<run_id>.{json,md}`.
- `tests/test_curator.py` — 10 tests, one per rule branch + the floor gate.
  **Suite now 69 passing; ruff clean on new files.**

**Decision rules (thresholds user-approved, baked as `Thresholds` dataclass — tune there):**

| Action | Rule | Meaning |
|---|---|---|
| DEMOTE | `mean_div_applicable < 0.2` | frontier model already nails it (the tier-2 over-keep mode) |
| PROMOTE | `div_applicable ≥ 0.6` and `quality ≥ 0.6` | validated load-bearing card |
| REWRITE | `div_applicable ≥ 0.6` and (`quality < 0.5` or `calib_gap ≥ 0.4`) | strong signal, weak delivery / judge mis-reads it |
| RETARGET | `mean_div_distractor ≥ 0.4` | trigger too broad — fires on wrong contexts |
| MERGE | co-surface on ≥3 shared tasks + claim/trigger Jaccard ≥ 0.3 | detect-and-flag only; no merged content drafted |

PROMOTE/DEMOTE/REWRITE are mutually exclusive (divergence-partitioned). RETARGET is
orthogonal and may accompany any. Below the floor → `insufficient_data`, never acted on.

### CORRECTION (2026-06-02): the n-floor must count DISTINCT tasks, not raw events

The 2026-06-01 finding below counted `n_applicable` as raw eval events. That was
**methodologically wrong** (user caught it): surfacing the same card on the same
task across N passes is re-measurement, not N independent observations. Per-card
median was 3 raw events but **1 distinct task** — 38/40 cards had their count
inflated purely by re-runs.

**Fixed** (commit `3b6a4aa`): `curator.py` now aggregates **two-level** — average
within a `(card, task)` pair across passes (denoise), then across distinct tasks
(equal weight) — and the floor counts **distinct applicable tasks**. New
`CardMetrics` fields: `n_applicable_tasks` (floor unit) + `n_applicable_events`
(transparency). Under corrected semantics, at `--n-floor 3` only **1** card cleared
(vs the bogus raw-event "promote=8/retarget=5"). The task set, not the pass count,
is the binding constraint. The lever is **task-set breadth**, not more passes.

### Task-set expansion + sound-evidence proposals (2026-06-02)

Authored **40 distinct-context positive tasks** (`eval/tasks/pos-110…203`, generator
`scripts/_author_tier1_tasks.py`) for a 10-card representative subset spanning the
rule branches, raising each to **5 distinct applicable tasks**. All retrieve their
target card in top-3; labels spot-read with user (single-label by primary focus —
keeps the sklearn near-miss discrimination signal). One baseline pass over the 40 new
+ 10 distractors (`pass-id tier1-expansion-baseline`, snapshot
`2026-06-02T16-48-27Z__66eef660`, mean div_positive 0.656). Report:
`loop/proposals/2026-06-02T17-02-47Z.{json,md}`.

**At `--n-floor 5` (now achievable): `promote=5, rewrite=1, retarget=6, keep=1,
demote=0, insufficient_data=65`.** The headline: **breadth overturned BOTH demote
hypotheses.**

| Card | thin (1 task) | sound (5 tasks) | flip |
|---|---|---|---|
| `lm-eval-yaml-include` | div 0.05 → demote | div 0.73 q0.63 → **PROMOTE** | thin evidence would have **wrongly archived a load-bearing card** |
| `fit-preprocessing` | div 0.22 → demote | div 0.45, distr 0.75 → **RETARGET** | trigger too broad, not frontier-nailed |

So the distinct-task floor isn't pedantry — at last session's raw-event `n_floor=3`
the loop *demoted* `lm-eval-yaml-include`; on sound evidence it *promotes* it.

Two honest sub-findings:
- **Judge mis-reads `lm-eval-yaml-include`**: calib_gap 0.85 (predicted low, observed
  0.73) → in `--use-judge` mode it would filter this card, wrongly. Real calibration gap.
- **MERGE didn't fire on the sklearn trio**: single-labelling by focus put the three
  near-duplicate sklearn cards on *disjoint* applicable tasks, so they share none. The
  redundancy surfaced as their RETARGET signals instead. The merge heuristic keys on
  co-*applicability*, not co-*retrieval* — a limitation to revisit.

**Run it:**
```bash
uv run python scripts/run_self_improvement.py --n-floor 10   # honest default (most insufficient)
uv run python scripts/run_self_improvement.py --n-floor 5    # subset cleared; rules fire on sound evidence
```

**Still downstream of Objective #1:** applying any proposal still goes through
verify-then-stage (the loop only proposes). The 40 new tasks' events are baseline-only
(no `judge_predicted_divergence`) — a `--use-judge` pass over them would populate
`calib_gap` on the new contexts. Remaining roadmap: extend breadth beyond the 10-card
subset, full ablation table (signature + context-window), 100+ card corpus, calibration
plot, writeup.

---

## Tier-3 ingestion backend = Paperclip — EVALUATED, candidate-generator only (2026-06-01)

**If you are picking up tier-3, read `tier3_paperclip_eval.md` first — full writeup, the
7 candidate cards, the reproduce commands, and the field mapping.** Summary:

- **Paperclip is installed** (`paperclip` 0.4.3 at `~/.local/bin/paperclip`, OAuth authed;
  Python SDK `gxl_paperclip`; Claude Code skill at `.claude/skills/paperclip/SKILL.md`).
  Skill loads only at session start (`/reload` or new session). It is a **biomedical
  full-text** backend (`/papers/`, `/fda/`, `/trials/`) — so tier-3 `source_repo` = paper
  DOI, `evidence_pointer` = paper line-anchor, not a commit SHA.
- **The `search → map` loop works and yields good raw material:** on "sparse multi-modal
  biological data," 7/7 bioRxiv method papers produced specific, counterfactual,
  schema-shaped candidates; reviews auto-SKIP. SONATA (diagonal-integration ambiguity) and
  UniVI (label-transfer F1 masks near-chance retrieval) are the strongest cautionary priors.
- **Verdict: candidate generator, NOT a card source.** `map` is an LLM reader and shows the
  **documented factual-drift signature** — spot-verify found a line pointer off by one
  (Multigrate L21→L22) and an invented "tri-modal" qualifier (ConvNet-VAE). Both claims were
  substantively true but neither could go straight to `cards/`.
- **Next steps (verify criteria in the eval doc):** (1) curation gate — drop priors frontier
  models already nail (the tier-2 lever; re-check Multigrate-style famous idioms via a
  both-branch check); (2) adapt `verify_cards.py` to grep `content.lines` and **re-anchor
  every `#L` line number**; (3) run the frozen eval framework against `cards_tier3/` + its own
  embedding index (`embeddings/corpus_tier3.npz`), same separability as tier-2; (4)
  hand-curate the first ~10 through verify before automating.
- **Friction the eval doc records so you don't rediscover it:** `map` console output shows
  only the first field — full structured answer is in the Paperclip **sandbox** at
  `/.gxl/map_<id>.txt` (read with `paperclip head`, not `cat`/`results --save` which were
  flaky). `/.gxl/` is the sandbox, not the repo's `.gxl/`. Every `search` requires `-s`.

---

## Tier-2 generalization test (2026-06-01) — DESIGN TRAVELS, greenlight full tier-2

**Goal:** before investing in a full ~50-card tier-2 corpus or the self-improvement
loop, prove the validated tier-1 design (judge-v2) travels to a second domain, cold,
with the judge prompt UNCHANGED. Cheap, high-signal.

**What was built (all kept separable from tier-1):**
- `cards_tier2/` — 18 cards, sub-area = **regularization heuristics + loss-function
  selection** (user-chosen via AskUserQuestion). Sources: PyTorch 2.12 generated docs
  (CrossEntropyLoss, BCEWithLogitsLoss, NLLLoss, Dropout, AdamW) + sklearn SGD &
  linear_model user-guide pages. Every card tagged `tier-2`. Tier-1 `cards/` is
  byte-for-byte untouched; separability mechanism = **subdir + tag + own embedding
  index** (`embeddings/corpus_tier2.npz`, gitignored — rebuild below).
- Verify-then-stage discipline held: extraction → `verify_cards.py` → 9 verbatim /
  6 faithful / **3 inferred-beyond-source** (the documented factual-drift mode:
  "incorrect results", "must sum to 1"). The 3 were rewritten to doc-faithful wording
  (reviewed verdicts, applied saved `suggested_fix`) and the residual must/required
  nit hand-tightened. 0 unsupported.
- `eval/tasks_tier2/` — 15 positives + 5 distractors (tier-1 ratio). Labels spot-read
  with user before any scored pass (kept pos-005 dual label; dist-003 split→abstain;
  kept pos-007/pos-015 AdamW contrast pair). `ml-pos-015` is a deliberate
  **concept-named probe** (prompt says "decoupled weight decay") — the tier-2 analog
  of tier-1's pos-016/018, to test whether that failure mode recurs.

**Three-pass results** (cards=18, tasks=20, k=3, `counterfactual.py` UNCHANGED;
snapshot `2026-06-01T20-22-37Z__3c379410`; transcripts in
`eval/results/tier2-{baseline,judge}/`):

| Metric | Tier-2 Baseline | **Tier-2 Judge** | (tier-1 judge-v2 ref) |
|---|---|---|---|
| abstention_precision | 0.00 | **1.00** | 0.90 |
| abstention_recall | 0.00 | **1.00** | 0.90 |
| label_overlap_rate | 1.00 | **1.00** | 0.92 |
| mean_div_positive | 0.393 | **0.537** | 0.614 |
| mean_div_distractor | 0.21 | **0.00** | 0.065 |
| surfacing_precision | 0.284 | **0.415** | 0.442 |
| n_with_surfaced | 20/20 | 15/20 | 26/35 |
| n_failed | 0 | 0 | 0 |

**Success criteria — all three hold:**
- abstention precision/recall ≳ 0.8 → **1.00 / 1.00** (beats tier-1's 0.90).
- mean_div_positive preserved/above its own baseline → **0.537 > 0.393** ✓.
- mean_div_distractor low → **0.00** (judge scored every distractor candidate ≤0.10).
- Bonus: label_overlap stayed 1.00 through the judge pass → **zero false negatives**,
  better than tier-1 (which lost pos-016/018).

**Does the bimodal score distribution survive?** Yes. 60 (task,card) judge predictions:
60% ≤0.2, 3% in 0.2–0.5, 7% in 0.5–0.8, 30% ≥0.8. Same bimodal shape as tier-1
(68% / 24%). Threshold tuning is still not the lever in tier-2.

**Does the "concept-named-in-prompt" failure mode reappear? NO.** pos-015 (prompt
explicitly names "decoupled weight decay") → judge scored the AdamW card 0.85 and
KEPT it; observed divergence 0.95. The tier-1 failure (judge drops a card because the
prompt names the discipline) did not recur here. Naming the concept did not fool the
judge in this domain.

**A different, milder gap shows up instead (the honest finding):** the judge
*over-keeps* famous PyTorch loss/dropout idioms that Sonnet 4.5 already handles
without the card. pos-002 (BCE logits), pos-004 (NLLLoss), pos-006 (dropout
`.eval()`), pos-014 (pos_weight shape) — judge predicted 0.75–0.95, but observed
divergence was 0.10–0.15 because the no-card branch already emits the correct fix
(spot-confirmed: branch A already writes `model.eval()` and passes raw logits). These
cards are on-topic and labelled-correct, just **below the counterfactual bar for a
frontier agent** — so they depress surfacing_precision without being judge errors.
This is the inverse of tier-1's over-skip.

**Secondary benefit observed:** judge filtering doesn't only abstain on distractors —
pruning bleed-over cards on positives *raised* divergence. pos-007 (0.00→0.95),
pos-012 (0.40→0.85), pos-015 (0.00→0.95): a single focused card flips the action
(Adam→AdamW, C→1/C) where a noisy unfiltered 3-card block did not.

**Verdict (one paragraph):** The design travels. With the judge prompt frozen, tier-2
hits perfect abstention (1.00/1.00) and zero false negatives while lifting positive
divergence above its own baseline and crushing distractor divergence to zero — the
bimodal distribution and the no-threshold-tuning conclusion both reproduce, and the
tier-1 concept-named failure mode does not recur. **Greenlight the full ~50-card
tier-2 corpus**, with one curation rule learned here: bias the build toward
*non-obvious, library-specific numeric/edge* priors (sklearn ridgecv α≠0, liblinear
intercept, Lasso α=1/C, SGD max_iter heuristic, AdamW-vs-Adam decoupling — all
strongly counterfactual) and *away from* famous framework idioms (softmax-before-CE,
sigmoid-before-BCE, `model.eval()` for dropout) that frontier models already nail —
those pass verification but add little counterfactual value. The judge generalizes;
the corpus curation bar is the lever, not the judge prompt.

**Rebuild tier-2 index / re-run (index is gitignored):**
```bash
AGENTIC_INSIGHTS_EMBED_INDEX=embeddings/corpus_tier2.npz \
  uv run python scripts/build_embeddings.py --cards-dir cards_tier2 --output embeddings/corpus_tier2.npz
AGENTIC_INSIGHTS_EMBED_INDEX=embeddings/corpus_tier2.npz \
  uv run python eval/runner.py --cards-dir cards_tier2 --tasks-dir eval/tasks_tier2 [--use-judge]
```

**Not mine, flagged not fixed (surgical-changes discipline):** `ruff check .` reports
7 pre-existing F541/F401 errors in `scripts/build_embeddings.py` and
`scripts/verify_cards.py` (both unmodified this session). Left untouched.

---

## What changed since the 2026-05-30 handoff

All three milestones from that handoff are now done and verified:

- **Milestone 3 (spot-read eval tasks).** Reviewed labels with user; `pos-018-go-fanout-crawler.json` had `conc-loopvar-capture-in-go-closure` dropped because the card's trigger scopes to pre-Go-1.22 and the task doesn't pin a Go version. `pos-016` and `pos-020` kept both their labels per user decision.
- **Milestone 2 (eval runner).** `eval/runner.py` built. Both-branch counterfactual eval, Opus 4.7 divergence judge, Sonnet 4.6 quality judge, per-task JSON transcripts in `eval/results/<pass_id>/`, stats sidecar appends via `record_eval_outcome`. Modes: `--dry-run`, `--use-judge`, `--judge-threshold`, `--limit`, `--snapshot-id`.
- **Milestone 1 (counterfactual judge).** `src/agentic_insights/judge/counterfactual.py` built. Sonnet 4.5 via OpenRouter. Hook wires the judge between retrieval and surfacing, opt-in via `AGENTIC_INSIGHTS_USE_JUDGE=1`. Runner also wires the judge via `--use-judge`. Per-card predictions land in `TaskResult.judge_predictions` for calibration. Fails open per card on errors.

Tests: 59 passing (44 prior + 5 runner + 12 judge - 2 overlap = 59). Lint clean (ruff).

Collateral: `stats.record_eval_outcome` signature relaxed to accept `judge_predicted_divergence: float | None` (baseline passes pre-milestone-1 need this).

## Three eval passes complete (2026-05-31)

All against snapshot of the same 49-card corpus + 35-task eval set.

| Metric | Baseline (no judge) | Judge-v1 (initial prompt) | **Judge-v2 (revised prompt)** |
|---|---|---|---|
| abstention_precision | 0.00 | 0.90 | **0.90** |
| abstention_recall | 0.00 | 0.90 | **0.90** |
| label_overlap_rate | 1.00 | 0.84 | **0.92** |
| mean_div_positive | 0.608 | 0.498 | **0.614** |
| mean_div_distractor | 0.05 | 0.07 | 0.065 |
| surfacing_precision | 0.456 | 0.432 | 0.442 |
| n_with_surfaced | 34/35 | 23/35 | 26/35 |
| n_failed | 1 | 0 | 0 |

Pass IDs (per-task transcripts in `eval/results/<id>/`):
- Baseline: `2026-05-31T00-21-41Z__4173bf60`
- Judge-v1: `2026-05-31T00-34-37Z__767a0858`
- Judge-v2: `2026-05-31T07-03-01Z__76b78b13`

Headline: **judge-v2 beats baseline on every axis that matters**. Abstention jumps from 0 → 0.90 while mean positive divergence stays slightly above baseline (cards judge keeps move the agent more than baseline's noisy top-3). Cost: 2 of 25 positives lost (pos-016, pos-018).

## Calibration findings (don't repeat the analysis blindly)

Predicted-score distribution is **bimodal** — 68% of scores ≤ 0.2 and 24% ≥ 0.8, with almost nothing in the 0.4-0.6 middle. **Threshold tuning is not the lever** — at the current bimodal distribution, sweeping 0.3-0.7 changes label_overlap by ≤0.04. Iterate the judge prompt, not the threshold.

Pearson r(predicted, baseline-observed) = 0.324 across 102 (task, card) pairs. Meaningful signal but not strong. Judge recall at threshold 0.5 is 0.33 — far too eager to say "skip."

## The remaining failure mode (next iteration target)

Two positive tasks still lose all their labelled cards in judge-v2:

- `pos-016-tigerstyle-add-buffer-pool` → `tigerbeetle-static-allocation-only` predicted 0.15
- `pos-018-go-fanout-crawler` → `conc-bounded-pool-instead-of-unbounded-go` predicted 0.35

Pattern: **the user's prompt explicitly names the discipline or library** ("This codebase follows TIGER STYLE", "we use github.com/sourcegraph/conc"). The judge concludes "the agent already has the context, no need to surface the card." Empirically wrong — the baseline observed divergence for pos-016 was 0.95 and pos-018 was 0.50, meaning the cards DID change the agent's action.

Next prompt iteration should add: **naming a concept ≠ knowing the specific instruction.** Mention TIGER STYLE doesn't mean the agent will remember "no runtime allocation"; using conc doesn't mean the agent will pick a bounded pool. The card supplies the *specific* instruction, not just the concept name.

## What to do next (user's directive: stop and commit)

User explicitly chose "stop here, commit milestone work + update handoff.md" after seeing the three-way comparison. Next session has three viable threads:

1. **One more judge-prompt iteration** targeting the "concept named in prompt" failure mode above. Cheapest path. ~$3 / 15 min. Diminishing returns — might fix the 2 cases or just shuffle scores.

2. **Week 2 / Day 13-14: corpus self-improvement loop.** Stats sidecars now have 3 passes of `(predicted, observed, quality)` data per card. Implement promote/demote/merge/rewrite against the n-floor (default n≥10) — though most cards have only 3 surfacing events, so the n-floor is largely not met. Either lower the floor for the v1 demo, or run more eval passes first.

3. **Week 3 / Day 15-17: tier-2 ML cards.** Build small ML-practice corpus (~50 cards: loss functions, fusion strategies, regularization heuristics) and re-run the same pipeline to show design generalizes beyond tier-1.

User leans pragmatic — push back if any of these would just produce noise.

## Open conversation threads not yet resolved

- The 2 remaining false negatives (concept-named-in-prompt failure mode). Iterate or accept.
- `dist-003-phone-regex` baseline pass got a JSON parse error from the divergence judge (Opus 4.7 emitted prose around JSON). Could harden `_judge_call` with brace-extraction; punted for now since it's 1/35 and the judge-v2 pass had 0 failures.
- Dedup prompt produces ~10-30% duplicates (carried from prior handoff).
- Verifier non-determinism on borderline cases (carried from prior handoff).
- DigitalOcean $250 credit still unspent.

## Important style/process reminders (carry over)

- Surface load-bearing decisions via `AskUserQuestion`. User has caught silent picks twice — listen to critiques and resolve them before moving on.
- Cards extracted with `scripts/extract_cards.py` must be source-verified via `scripts/verify_cards.py` before promoting from `cards_staging/` to `cards/`. Two failure modes documented in [[feedback-card-quality-discipline]] memory.
- `.env` loading: hook scripts do NOT call `load_dotenv` — they rely on the user's shell environment. Subprocess-invoked scripts (smoke_test, extract_cards, runner) DO call `load_dotenv` lazily inside `main()` so they don't pollute test process env. (The runner's `load_dotenv` was originally at module load and broke `test_hook_e2e` — that's why it now lives inside `main()`.)
- TigerBeetle cards' triggers are manually re-scoped to require codebase-opt-in signals. Don't undo this.

## Architecture map (current)

```
src/agentic_insights/
  judge/
    __init__.py
    counterfactual.py            # ← NEW in this session
  hook/
    user_prompt_submit.py        # ← MODIFIED: judge wiring (opt-in)
    pre_tool_use.py
    session_state.py
    formatter.py
    _common.py
  retrieval/
  schema.py
  stats.py                       # ← MODIFIED: predicted_divergence accepts None
  snapshots.py

eval/
  runner.py                      # ← NEW: --use-judge, --judge-threshold, --limit, --dry-run
  tasks/                         # ← pos-018 label revised
  results/                       # ← 3 new passes (baseline, judge-v1, judge-v2)
    2026-05-31T00-21-41Z__4173bf60/   # baseline
    2026-05-31T00-34-37Z__767a0858/   # judge-v1
    2026-05-31T07-03-01Z__76b78b13/   # judge-v2

tests/
  test_eval_runner.py            # ← NEW (6 tests)
  test_judge_counterfactual.py   # ← NEW (12 tests)

stats/<card_id>.jsonl            # appended by all 3 eval passes
corpus_snapshots/                # 3 new snapshots created by the eval passes
```

## How to resume

```bash
cd /Users/rishabhranjan/agentic-insights/
uv sync --extra dev
uv run --extra dev pytest -q                          # 59 tests
uv run python eval/runner.py --dry-run --limit 5      # sanity-check retrieval
uv run python eval/runner.py --use-judge --limit 1    # live smoke (~$0.10)

# Then start on whichever thread above the user prioritizes.
```
