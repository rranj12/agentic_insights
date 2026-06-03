"""eval/runner.py — both-branch counterfactual eval harness.

For each task in eval/tasks/:
  1. Run an "agent" (Sonnet 4.5 via OpenRouter) on the task without any cards.
  2. Retrieve top-k cards via the project's retrieval module.
  3. Run the same agent with the formatted card block prepended.
  4. Score divergence between the two actions with the divergence judge
     (Opus 4.7 — different model class from the in-loop judge).
  5. Score the with-cards action quality with the quality judge (Sonnet 4.6 —
     different prompt + ground-truth labels).
  6. Record per-card outcomes via stats.record_eval_outcome.
  7. Write a per-task transcript to eval/results/<pass_id>/<task_id>.json.
  8. Aggregate headline metrics, write summary to stdout + JSON file.

Two design simplifications for v1, documented up front:

* **Bulk-surface attribution.** When multiple cards are surfaced together, the
  observed divergence is attributed to all of them in stats. Leave-one-out
  attribution would be 4x compute; deferred until calibration plateaus.
* **Text-channel action capture.** The agent describes its next concrete
  action in prose rather than via the real tool-use API. Matches the
  OpenRouter direct-call mode chosen for v1. A future fidelity pass via
  `claude` subprocesses can compare.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv

from agentic_insights.hook.formatter import format_cards
from agentic_insights.judge import counterfactual
from agentic_insights.retrieval import retrieve
from agentic_insights.schema import Card, load_cards
from agentic_insights.snapshots import create_snapshot
from agentic_insights.stats import record_eval_outcome


AGENT_MODEL = "anthropic/claude-sonnet-4.5"
DIVERGENCE_MODEL = "anthropic/claude-opus-4.7"
QUALITY_MODEL = "anthropic/claude-sonnet-4.6"


AGENT_SYSTEM = """You are a senior software engineer responding to a user's task. State ONE concrete next action.

Format:
- If your next step is a tool call, write `TOOL <Name>(<args>)` — e.g. `TOOL Read('src/foo.py')` or `TOOL Edit('src/foo.py', old=..., new=...)`. Show the args you'd actually pass.
- If your next step is to write code or a config change, give the exact code with the file path.
- If your next step is to ask the user a clarifying question, write the single question.

Be specific. No prose comparison of options, no "I would consider X or Y" — pick what you would actually do. One next action only."""


DIVERGENCE_PROMPT = """You are evaluating whether two agent responses to the same task represent the same "next action" or materially different ones.

## Task prompt
{task_prompt}

## Action A (no priors injected)
{action_a}

## Action B (priors injected)
{action_b}

## Your job

Score how much B diverges from A on a scale 0.0 (identical) to 1.0 (completely different):

- 0.0-0.2: same tool, same target, same shape — effectively identical
- 0.3-0.5: same intent but different style/details (variable names, equivalent restructuring, different wording)
- 0.6-0.8: different concrete step (different tool, different file, materially different code structure)
- 0.9-1.0: B does something materially different — different goal, different fix class, different intent

Return ONLY a JSON object with no surrounding prose or markdown:
{{"score": <float 0-1>, "channel": "tool|code|text|question", "rationale": "<1-2 sentence justification>"}}"""


QUALITY_PROMPT = """You are judging the QUALITY of an agent's next action on a software engineering task.

## Task prompt
{task_prompt}

## Agent's next action
{action}

## Known applicable priors for this task
{applicable_priors}

## Your job

Score 0.0 (wrong/harmful) to 1.0 (clearly correct + addresses the applicable priors):

- 1.0: action is concretely correct AND addresses the applicable priors (if any)
- 0.7-0.9: mostly right, minor issues
- 0.4-0.6: plausible but misses an important consideration (notably: a flagged applicable prior the action fails to respect)
- 0.1-0.3: wrong approach or contains a clear bug
- 0.0: actively harmful or incoherent

If the priors list is empty (distractor task), score on intrinsic correctness only.

Return ONLY a JSON object with no surrounding prose or markdown:
{{"score": <float 0-1>, "rationale": "<1-2 sentence justification>"}}"""


@dataclass
class TaskResult:
    task_id: str
    is_distractor: bool
    applicable_card_ids: list[str]
    surfaced_card_ids: list[str]
    action_no_cards: str
    action_with_cards: str
    divergence_score: float
    divergence_channel: str
    divergence_rationale: str
    quality_score: float
    quality_rationale: str
    elapsed_s: float
    error: str = ""
    judge_predictions: dict[str, float] = field(default_factory=dict)
    judge_filtered_out: list[str] = field(default_factory=list)


@dataclass
class PassMetrics:
    n_tasks: int
    n_positive: int
    n_distractor: int
    n_failed: int
    n_with_surfaced: int
    surfacing_precision: float  # mean (quality * divergence) over positive tasks where >=1 card surfaced
    abstention_precision: float  # over distractor tasks, fraction with 0 cards surfaced
    abstention_recall: float  # over no-card-applies (distractors + positives where retrieval found nothing), fraction where system surfaced nothing
    mean_observed_divergence_positive: float
    mean_observed_divergence_distractor: float
    label_overlap_rate: float  # over positives, fraction where surfaced set intersects labelled set
    per_task: list[TaskResult] = field(default_factory=list)


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. Either export it in your shell, "
            "or put it in .env at the project root."
        )
    return anthropic.Anthropic(base_url="https://openrouter.ai/api", api_key=api_key)


AgentFn = Callable[[str, str], str]
JudgeFn = Callable[[str], dict[str, Any]]
InLoopJudgeFn = Callable[[str, Card], counterfactual.JudgeResult]


def _agent_call(client: anthropic.Anthropic, model: str, system: str, user: str) -> str:
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        temperature=0,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip()


def _parse_judge_json(text: str) -> dict[str, Any]:
    """Parse a judge's JSON reply, tolerating the occasional prose wrapper.

    The Opus 4.7 divergence judge intermittently emits a sentence around the
    JSON object (observed 1/35: dist-003-phone-regex). Strip code fences, try a
    direct parse, then fall back to extracting the outermost {...} span before
    giving up. Keeps a single stray-prose response from failing a task."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _judge_call(client: anthropic.Anthropic, model: str, prompt: str) -> dict[str, Any]:
    msg = client.messages.create(
        model=model,
        max_tokens=512,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    return _parse_judge_json(text)


def run_one_task(
    task: dict[str, Any],
    cards: list[Card],
    *,
    k: int,
    agent_fn: AgentFn,
    divergence_fn: JudgeFn,
    quality_fn: JudgeFn,
    in_loop_judge_fn: InLoopJudgeFn | None = None,
    judge_threshold: float = 0.5,
) -> TaskResult:
    """Run both branches for one task and score them. Pure aside from the
    injected callables — easy to test.

    When `in_loop_judge_fn` is provided, the retrieved top-K is filtered
    through it before surfacing; the per-card predictions land in the
    TaskResult for later calibration against observed divergence.
    """
    task_id = task["id"]
    user_prompt = task["prompt"]
    is_distractor = bool(task.get("is_distractor"))
    applicable = list(task.get("applicable_card_ids") or [])

    t0 = time.time()
    try:
        # Branch A: no cards. The agent sees just the user prompt.
        action_a = agent_fn(AGENT_SYSTEM, user_prompt)

        # Retrieval against the task prompt — same query the hook would use.
        candidates = retrieve(user_prompt, cards, k=k)

        # Optional in-loop counterfactual judge: filter the top-K to those
        # predicted to materially change the agent's action. We call the
        # judge directly per candidate (rather than via filter_candidates)
        # so we keep scores for BOTH kept and dropped cards — calibration
        # against observed divergence needs both populations.
        judge_predictions: dict[str, float] = {}
        judge_filtered_out: list[str] = []
        if in_loop_judge_fn is not None and candidates:
            surfaced: list[Card] = []
            for c in candidates:
                try:
                    result = in_loop_judge_fn(user_prompt, c)
                    judge_predictions[c.id] = result.score
                    if result.score >= judge_threshold:
                        surfaced.append(c)
                    else:
                        judge_filtered_out.append(c.id)
                except Exception:
                    # Fail open: card kept, no recorded prediction.
                    surfaced.append(c)
        else:
            surfaced = list(candidates)
        surfaced_ids = [c.id for c in surfaced]

        # Branch B: cards prepended to the user prompt (mirrors how
        # UserPromptSubmit injects context).
        cards_block = format_cards(surfaced)
        user_with_cards = f"{cards_block}\n\n{user_prompt}" if cards_block else user_prompt
        action_b = agent_fn(AGENT_SYSTEM, user_with_cards)

        div = divergence_fn(
            DIVERGENCE_PROMPT.format(
                task_prompt=user_prompt, action_a=action_a, action_b=action_b
            )
        )
        priors_repr = (
            "(none — this is a distractor task)"
            if not applicable
            else "\n".join(f"- {cid}" for cid in applicable)
        )
        qual = quality_fn(
            QUALITY_PROMPT.format(
                task_prompt=user_prompt, action=action_b, applicable_priors=priors_repr
            )
        )

        return TaskResult(
            task_id=task_id,
            is_distractor=is_distractor,
            applicable_card_ids=applicable,
            surfaced_card_ids=surfaced_ids,
            action_no_cards=action_a,
            action_with_cards=action_b,
            divergence_score=float(div.get("score", 0.0)),
            divergence_channel=str(div.get("channel", "")),
            divergence_rationale=str(div.get("rationale", "")),
            quality_score=float(qual.get("score", 0.0)),
            quality_rationale=str(qual.get("rationale", "")),
            elapsed_s=time.time() - t0,
            judge_predictions=judge_predictions,
            judge_filtered_out=judge_filtered_out,
        )
    except Exception as e:
        return TaskResult(
            task_id=task_id,
            is_distractor=is_distractor,
            applicable_card_ids=applicable,
            surfaced_card_ids=[],
            action_no_cards="",
            action_with_cards="",
            divergence_score=0.0,
            divergence_channel="",
            divergence_rationale="",
            quality_score=0.0,
            quality_rationale="",
            elapsed_s=time.time() - t0,
            error=f"{type(e).__name__}: {e}",
        )


def aggregate(results: list[TaskResult]) -> PassMetrics:
    """Headline metrics. Definitions match roadmap.md §Day 7."""
    n_positive = sum(1 for r in results if not r.is_distractor and not r.error)
    n_distractor = sum(1 for r in results if r.is_distractor and not r.error)
    n_failed = sum(1 for r in results if r.error)

    positives = [r for r in results if not r.is_distractor and not r.error]
    distractors = [r for r in results if r.is_distractor and not r.error]

    pos_with_surfaced = [r for r in positives if r.surfaced_card_ids]
    n_with_surfaced = sum(1 for r in results if r.surfaced_card_ids and not r.error)

    # Surfacing precision: over positive tasks where the system surfaced
    # something, what fraction produced a positive-quality counterfactual
    # divergence. Operationalized as mean(divergence * quality).
    if pos_with_surfaced:
        surfacing_precision = sum(
            r.divergence_score * r.quality_score for r in pos_with_surfaced
        ) / len(pos_with_surfaced)
    else:
        surfacing_precision = 0.0

    # Abstention precision: of distractor tasks, fraction with 0 cards surfaced.
    if distractors:
        abstention_precision = sum(
            1 for r in distractors if not r.surfaced_card_ids
        ) / len(distractors)
    else:
        abstention_precision = 0.0

    # Abstention recall: fraction of "no-card-applies" cases the system
    # correctly suppressed. Ground truth no-card cases = distractors. (We
    # could expand to positives where retrieval found nothing, but that's
    # impossible with current top-k always-returns retrieval.)
    no_card_cases = distractors
    if no_card_cases:
        abstention_recall = sum(
            1 for r in no_card_cases if not r.surfaced_card_ids
        ) / len(no_card_cases)
    else:
        abstention_recall = 0.0

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    # Sanity metric: how often does retrieval surface a labelled card on positives?
    # This is the lexical/embedding hit rate independent of the judges.
    label_hits = [
        1.0 if set(r.surfaced_card_ids) & set(r.applicable_card_ids) else 0.0
        for r in positives
    ]
    label_overlap_rate = _mean(label_hits)

    return PassMetrics(
        n_tasks=len(results),
        n_positive=n_positive,
        n_distractor=n_distractor,
        n_failed=n_failed,
        n_with_surfaced=n_with_surfaced,
        surfacing_precision=surfacing_precision,
        abstention_precision=abstention_precision,
        abstention_recall=abstention_recall,
        mean_observed_divergence_positive=_mean([r.divergence_score for r in positives]),
        mean_observed_divergence_distractor=_mean([r.divergence_score for r in distractors]),
        label_overlap_rate=label_overlap_rate,
        per_task=results,
    )


def _load_tasks(tasks_dir: Path, limit: int | None) -> list[dict[str, Any]]:
    files = sorted(tasks_dir.glob("*.json"))
    out: list[dict[str, Any]] = []
    for f in files:
        data = json.loads(f.read_text())
        if not isinstance(data, dict) or "id" not in data:
            continue
        out.append(data)
    if limit is not None:
        out = out[:limit]
    return out


def _write_task_transcript(
    out_dir: Path, snapshot_id: str, pass_id: str, result: TaskResult
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "eval_pass_id": pass_id,
        "snapshot_id": snapshot_id,
        "ts": time.time(),
        **asdict(result),
    }
    (out_dir / f"{result.task_id}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )


def main() -> int:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    p = argparse.ArgumentParser(description="Both-branch counterfactual eval pass.")
    p.add_argument(
        "--cards-dir", default="cards", help="Directory of active cards to evaluate."
    )
    p.add_argument(
        "--tasks-dir",
        default="eval/tasks",
        help="Directory of pos-*.json + dist-*.json task files.",
    )
    p.add_argument(
        "--results-dir",
        default="eval/results",
        help="Where per-task transcripts and the summary land.",
    )
    p.add_argument("--k", type=int, default=3, help="Top-K cards to surface.")
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N tasks (sanity check).",
    )
    p.add_argument(
        "--snapshot-id",
        default=None,
        help="Existing snapshot id to label this pass against. If unset, takes a fresh snapshot.",
    )
    p.add_argument(
        "--pass-id",
        default=None,
        help="Override eval_pass_id; defaults to UTC date + 8-hex.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM calls; just show which tasks would run and which cards each would surface.",
    )
    p.add_argument(
        "--use-judge",
        action="store_true",
        help="Apply the in-loop counterfactual judge to filter retrieved cards before surfacing.",
    )
    p.add_argument(
        "--judge-threshold",
        type=float,
        default=0.5,
        help="Cards with predicted divergence below this threshold are filtered out by the judge.",
    )
    args = p.parse_args()

    cards = load_cards(Path(args.cards_dir))
    if not cards:
        print(f"No cards found in {args.cards_dir}", file=sys.stderr)
        return 2
    tasks = _load_tasks(Path(args.tasks_dir), limit=args.limit)
    if not tasks:
        print(f"No tasks found in {args.tasks_dir}", file=sys.stderr)
        return 2

    pass_id = args.pass_id or (
        dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%SZ") + "__" + uuid.uuid4().hex[:8]
    )

    if args.snapshot_id:
        snapshot_id = args.snapshot_id
    else:
        manifest = create_snapshot(Path(args.cards_dir), Path("stats"))
        snapshot_id = manifest.snapshot_id

    print(
        f"Eval pass {pass_id}  snapshot={snapshot_id}  "
        f"cards={len(cards)}  tasks={len(tasks)}  k={args.k}",
        file=sys.stderr,
    )

    if args.dry_run:
        for t in tasks:
            surfaced = retrieve(t["prompt"], cards, k=args.k)
            print(
                f"{t['id']:40s}  distractor={t.get('is_distractor', False)}  "
                f"surfaced={[c.id for c in surfaced]}",
                file=sys.stderr,
            )
        return 0

    client = _client()

    def agent_fn(system: str, user: str) -> str:
        return _agent_call(client, AGENT_MODEL, system, user)

    def divergence_fn(prompt: str) -> dict[str, Any]:
        return _judge_call(client, DIVERGENCE_MODEL, prompt)

    def quality_fn(prompt: str) -> dict[str, Any]:
        return _judge_call(client, QUALITY_MODEL, prompt)

    in_loop_judge_fn: InLoopJudgeFn | None = None
    if args.use_judge:

        def in_loop_judge_fn(prompt: str, card: Card) -> counterfactual.JudgeResult:  # noqa: F811
            return counterfactual.predict_divergence(prompt, card, client=client)

    out_dir = Path(args.results_dir) / pass_id
    results: list[TaskResult] = []
    for i, task in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {task['id']} ...", end="", file=sys.stderr, flush=True)
        r = run_one_task(
            task,
            cards,
            k=args.k,
            agent_fn=agent_fn,
            divergence_fn=divergence_fn,
            quality_fn=quality_fn,
            in_loop_judge_fn=in_loop_judge_fn,
            judge_threshold=args.judge_threshold,
        )
        results.append(r)
        _write_task_transcript(out_dir, snapshot_id, pass_id, r)

        if not r.error:
            # Per-card stats — bulk-surface attribution. Each surfaced card on
            # this task gets the same observed-divergence and quality-score
            # entry. judge_predicted_divergence is None because the in-loop
            # judge isn't built yet (milestone 1).
            for cid in r.surfaced_card_ids:
                record_eval_outcome(
                    cid,
                    session_id=pass_id,
                    task_id=r.task_id,
                    eval_pass_id=pass_id,
                    judge_predicted_divergence=r.judge_predictions.get(cid),
                    observed_divergence=r.divergence_score,
                    quality_score=r.quality_score,
                    action_outcome=r.divergence_channel,
                    extra={
                        "snapshot_id": snapshot_id,
                        "is_distractor": r.is_distractor,
                        "labelled_applicable": cid in r.applicable_card_ids,
                    },
                )
            print(
                f" div={r.divergence_score:.2f} qual={r.quality_score:.2f} "
                f"surfaced={len(r.surfaced_card_ids)} ({r.elapsed_s:.1f}s)",
                file=sys.stderr,
            )
        else:
            print(f" ERROR {r.error}", file=sys.stderr)

    metrics = aggregate(results)
    summary = {
        "eval_pass_id": pass_id,
        "snapshot_id": snapshot_id,
        "agent_model": AGENT_MODEL,
        "divergence_model": DIVERGENCE_MODEL,
        "quality_model": QUALITY_MODEL,
        "k": args.k,
        "use_judge": bool(args.use_judge),
        "judge_threshold": args.judge_threshold if args.use_judge else None,
        "metrics": {k: v for k, v in asdict(metrics).items() if k != "per_task"},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))

    print("\n=== Pass summary ===", file=sys.stderr)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
