# Handoff — agentic-insights (state as of 2026-05-31)

Continuing the prior-knowledge surfacing project. Memory directory at `~/.claude/projects/-Users-rishabhranjan-agentic-insights/memory/` — read first.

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
