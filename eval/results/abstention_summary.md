# Abstention & Divergence Summary (baseline vs judge)

This artifact reports per-tier **abstention precision/recall** and **divergence separation**
(positive vs distractor), comparing the **baseline** pass (no judge / cards always injected)
against the **judge** pass (judge filters retrieved cards at threshold 0.5) for all three tiers.

Numbers are pulled **verbatim** from the committed `summary.json` `metrics` blocks of existing
scored eval passes — this is **not a fresh run**. The transcripts and summaries analyzed are the
committed artifacts under `eval/results/`.

Passes analyzed (confirmed via each `summary.json` `use_judge` field):

| Tier | Pass | `eval_pass_id` / dir | `use_judge` |
|---|---|---|---|
| 1 | baseline | `2026-05-31T00-21-41Z__4173bf60` | (absent → baseline) |
| 1 | judge (v2) | `2026-05-31T07-03-01Z__76b78b13` | `true` |
| 2 | baseline | `tier2-baseline` | `false` |
| 2 | judge | `tier2-judge` | `true` |
| 3 | baseline | `2026-06-02T08-27-16Z__8212662c` | `false` |
| 3 | judge | `2026-06-02T08-32-17Z__09f05cfc` | `true` |

All passes: agent `claude-sonnet-4.5`, divergence model `claude-opus-4.7`,
quality model `claude-sonnet-4.6`, `k=3`, judge threshold `0.5`.

Column mapping: `mean_div_positive` = `mean_observed_divergence_positive`,
`mean_div_distractor` = `mean_observed_divergence_distractor`.

## Metrics

| tier | pass | abstention_precision | abstention_recall | mean_div_positive | mean_div_distractor | surfacing_precision | label_overlap_rate | n_with_surfaced | n_failed |
|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline | 0.0 | 0.0 | 0.608 | 0.05 | 0.4565 | 1.0 | 34 | 1 |
| 1 | judge | 0.9 | 0.9 | 0.614 | 0.065 | 0.4422 | 0.92 | 26 | 0 |
| 2 | baseline | 0.0 | 0.0 | 0.3933 | 0.21 | 0.2837 | 1.0 | 20 | 0 |
| 2 | judge | 1.0 | 1.0 | 0.5367 | 0.0 | 0.4147 | 1.0 | 15 | 0 |
| 3 | baseline | 0.0 | 0.0 | 0.7417 | 0.24 | 0.5763 | 1.0 | 17 | 0 |
| 3 | judge | 1.0 | 1.0 | 0.7292 | 0.09 | 0.5344 | 1.0 | 12 | 0 |

## Takeaways

- **Tier-1:** judge lifts abstention precision/recall from 0.00/0.00 to 0.90/0.90 while preserving
  positive divergence (0.608 → 0.614) and holding distractor divergence near zero (0.05 → 0.065).
- **Tier-2:** judge lifts abstention from 0.00/0.00 to a perfect 1.00/1.00 and drives distractor
  divergence to exactly 0.0, while positive divergence actually *rises* (0.393 → 0.537).
- **Tier-3:** judge lifts abstention from 0.00/0.00 to 1.00/1.00 and cuts distractor divergence
  0.24 → 0.09, with positive divergence essentially flat (0.742 → 0.729).
