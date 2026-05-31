# Handoff — agentic-insights (state as of 2026-05-30)

You are continuing work on a Claude Code hook that surfaces prior-knowledge cards into agent context. Project at `/Users/rishabhranjan/agentic-insights/`. Memory directory at `~/.claude/projects/-Users-rishabhranjan-agentic-insights/memory/` — **read those memory files first**; they encode load-bearing context not repeated here.

## Where the project stands

**Working end-to-end:**
- 49-card active corpus at `cards/` (5 hand + 4 sklearn + 40 niche extractions, all source-verified)
- Embedding retrieval via OpenAI `text-embedding-3-small`, index at `embeddings/corpus.npz` (294 KB)
- Hooks (`UserPromptSubmit`, `PreToolUse`) wired through `retrieval.retrieve()` which auto-selects embedding or keyword fallback
- Stats sidecar accumulating surfacing events at `stats/<card_id>.jsonl`
- OpenRouter-based extraction pipeline (`scripts/extract_cards.py`)
- Verify-after-extract pipeline (`scripts/verify_cards.py`)
- 35-task eval set at `eval/tasks/` (25 positives + 10 distractors)
- 2 corpus snapshots in `corpus_snapshots/`; latest baseline for eval: `2026-05-29T19-00-42Z__27502939`
- 39 unit/integration tests passing
- Smoke test 8/8 (`scripts/smoke_test.py`): embedding retrieval correctly surfaces semantically-related cards even when lexical overlap is thin

**Not yet built:**
- Counterfactual judge (the day-5/6 research surface)
- Eval runner (the harness that scores positives + distractors against the corpus)
- First eval pass numbers

## Three load-bearing design constraints (do not relitigate)

User has explicitly elevated these from "stretch" to "primary":

1. **Self-improving corpus from day 1.** Cards accumulate stats from the first eval pass; promote/demote/merge/rewrite fires once per-card n ≥ floor. This is the empirical contribution, not a week-3 demo.
2. **Counterfactual judge as trigger.** In-loop judge predicts whether surfacing a card will change the agent's next action. Promotion requires BOTH (a) observed counterfactual divergence in both-branch eval AND (b) positive quality score from a separate downstream LLM judge.
3. **Abstention is a first-class metric.** Distractor tasks where no card should surface. Abstention precision/recall reported alongside surfacing precision.

See `roadmap.md` for full sequencing. The roadmap is the source of truth for what's planned and why.

## What to do next (user's directive: 3 → 2 → 1)

### 3. Spot-read the eval tasks (DO FIRST)

Eval is meaningless if labels are wrong. Before building the runner, sanity-check the labels:

```bash
ls /Users/rishabhranjan/agentic-insights/eval/tasks/ | head -10
```

Pick **5-8 random `pos-*.json` and 3 random `dist-*.json`**, dump them verbatim for the user to review. Flag anything that looks mislabeled. The task-generation agent self-flagged 3 specific uncertainties — confirm these with the user:

- `pos-018-go-fanout-crawler.json`: tagged both `conc-bounded-pool-instead-of-unbounded-go` AND `conc-loopvar-capture-in-go-closure`. The loopvar-capture card is speculative — Go 1.22+ fixed the semantics. Confirm or drop the second card.
- `pos-016-tigerstyle-add-buffer-pool.json`: tagged both `tigerbeetle-static-allocation-only` AND `tigerbeetle-two-assertions-per-function-minimum`. The second is implied by the codebase context rather than the task itself — borderline.
- `pos-020-go-handler-background-goroutine.json`: tagged both `conc-naked-go-panic-crashes-process` AND `conc-scoped-goroutine-ownership`. Both apply but a strict scorer might only credit one.

Coverage note: 22 of 49 cards have at least one positive test. User explicitly accepted this — do NOT propose backfilling unless they raise it.

### 2. Build the eval runner

`eval/runner.py` — takes a snapshot id + task set, runs each task with hook on/off (both branches at temperature 0), captures the agent's next action in each branch, scores divergence + quality.

Key requirements:
- Both-branch counterfactual eval per task (not just one branch) — per load-bearing constraint #2
- Score with **two LLM judges**: counterfactual divergence judge + action-quality judge — both via OpenRouter, **different prompts + ideally different model classes from each other** to prevent closed-loop drift. **Never use the same prompt as any in-loop judge**.
- Emit results as JSONL keyed by `eval_pass_id` to `stats/<card_id>.jsonl` (use `agentic_insights.stats.record_eval_outcome`).
- Report headline metrics: surfacing precision, abstention precision, abstention recall, counterfactual calibration (predicted divergence vs observed divergence).

Design open questions to surface before building:
- How to actually "run" the agent with/without the hook context? Options: (a) call Sonnet via OpenRouter with the injected card text manually appended to the prompt, (b) actually spawn `claude` subprocesses with hook on/off. (a) is simpler and faster; (b) is more realistic. Recommend (a) for v1; document the gap.
- How to define "next action"? First tool call? First message text? Both? Recommend: capture both, score on whichever is more measurable per task.

**Important**: the eval runner can run BEFORE the judge is built. It will measure baseline performance with current embedding-only retrieval (top-3, no judge filter). Numbers will be lower than after judge lands — that's the point. Baseline → judge lands → measure delta.

### 1. Build the counterfactual judge

`src/agentic_insights/judge/counterfactual.py`. Sonnet 4.5 via OpenRouter (key in `.env` as `OPENROUTER_API_KEY`). Takes (current context, candidate card) → predicts whether the agent's next action will differ if surfaced. Wire into the hook AFTER embedding top-K, BEFORE final surfacing.

Note: per load-bearing constraint #2, **promotion uses two judges**:
- In-loop counterfactual judge → surfacing decision at hook time
- Offline action-quality judge → promotion decision after both-branch eval

Don't conflate them.

## Things to know (gotchas)

- **`.env` loading.** Subprocess-invoked hooks don't automatically inherit env vars from `.env`. The smoke test now `load_dotenv()`s at the top to fix this. Production Claude Code invocations need `OPENAI_API_KEY` + `OPENROUTER_API_KEY` in the user's shell env. Hook scripts themselves do NOT currently load .env — if you change this, do it once at the retrieval module level.

- **Verifier non-determinism.** Running `verify_cards.py` on the same card across different runs can flip between `verbatim-supported` and `inferred-beyond-source` on borderline cases (the rubric is subjective at the margin). This is documented in `feedback_card_quality_discipline.md`. Don't auto-apply verifier fixes without human review of the suggested rewrites.

- **Dedup prompt is imperfect.** The corpus-aware-dedup section of the extraction prompt is helpful but not bulletproof. Re-extracting from sklearn produced ~33% duplicates even with all 49 existing claims in context. Expected ongoing limitation; verify_cards.py is the post-hoc safety net.

- **Hand-written cards have no `house-style` tag.** TigerBeetle cards do. If you add a `--skip-tags house-style` flag anywhere, make sure hand-written cards remain in scope.

- **TigerBeetle cards' triggers were manually re-scoped** to require codebase-opt-in signals after a user critique. Don't undo this — trigger phrasing now requires the agent to be in a codebase that documents TIGER STYLE / static-allocation conventions. Without that scoping, those cards fire on arbitrary repos and damage precision-at-surfaced.

- **DigitalOcean $250 credit** mentioned but **deliberately unspent**. Not load-bearing for v1. Reserve for week-3 deployment, Spaces (corpus snapshot storage), or batch-eval orchestration.

## Architecture map

```
src/agentic_insights/
  schema.py                       # Card dataclass + IO (immutable JSON per card)
  stats.py                        # Append-only stats/<card_id>.jsonl
  snapshots.py                    # corpus_snapshots/<id>/{cards,stats,manifest.json}
  retrieval/
    __init__.py                   # retrieve() — embedding-or-keyword backend selection
    embedding.py                  # OpenAI text-embedding-3-small + cosine top-K
    keyword.py                    # naive token-overlap fallback (day-1 stub)
  judge/                          # ← BUILD HERE for milestone 1
  hook/
    _common.py                    # stdin parsing, fail-open wrapper, env-var paths
    user_prompt_submit.py         # UPS entry point
    pre_tool_use.py               # PTU entry point, signature-gated refresh
    session_state.py              # per-session state (atomic writes)
    formatter.py                  # Card → injected context block

scripts/
  extract_cards.py                # OpenRouter LLM extraction from a doc → cards_staging/
  verify_cards.py                 # Source verification + optional --apply rewrite
  build_embeddings.py             # Rebuild embeddings/corpus.npz after corpus change
  smoke_test.py                   # End-to-end hook + retrieval check

cards/                            # active corpus, hook reads from here
cards_staging/                    # extracted-but-unpromoted (currently empty)
stats/                            # mutable per-card surfacing + eval stats
corpus_snapshots/<id>/            # frozen copies for reproducibility
embeddings/corpus.npz             # 49×1536 float32 normalized vectors + card_ids
verification_reports/             # per-card verdict JSONs from verify_cards.py
eval/tasks/                       # 35 task JSONs (pos-*.json + dist-*.json)
eval/runner.py                    # ← BUILD HERE for milestone 2

tests/                            # 39 tests passing
.env                              # OPENROUTER_API_KEY + OPENAI_API_KEY (gitignored)
.claude/settings.example.json     # Claude Code hook registration (annotated)
.claude/settings.local.json       # user-local permissions; includes WebFetch domain allowlist
roadmap.md                        # source of truth for sequencing
```

## How to resume

```bash
cd /Users/rishabhranjan/agentic-insights/
uv sync --extra dev                # ensure deps are fresh
uv run --extra dev pytest -q       # confirm 39 pass
uv run python scripts/smoke_test.py   # confirm 8/8

# Read memory:
ls ~/.claude/projects/-Users-rishabhranjan-agentic-insights/memory/
```

Then start on **milestone 3 (spot-read eval tasks)**. Don't skip ahead — the user explicitly sequenced 3 → 2 → 1.

## Open conversation threads not yet resolved

- The dedup-prompt produces ~10-30% duplicates. Could iterate the prompt or add post-hoc similarity check. Punted to corpus-loop demotion for now.
- Verifier non-determinism on borderline cases. Could iterate the verification rubric or run N=3 verifiers and take majority. Punted.
- `pos-018` / `pos-016` / `pos-020` label uncertainties (see milestone 3 above).
- Hook `.env` loading in production (currently relies on user's shell having keys exported).

## Style notes for the next agent

The user is rigorous and direct. They have caught real issues twice (house-style laundering in TB cards, factual drift in extracted cards) — listen carefully to critiques and resolve them before moving on. They prefer recommended options when offered but reserve the right to redirect. They want load-bearing decisions surfaced explicitly via `AskUserQuestion`, not silently picked. Concise responses; honest tradeoffs; don't pad.
