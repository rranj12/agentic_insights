# Tier-3 ingestion evaluation — Paperclip as the search→map backend (2026-06-01)

**Question:** Can Paperclip's `search → grep → map` loop produce schema-ready, specific,
provenance-bearing cards for **tier-3 (scientific priors)** — the ML-for-biology
deployment target — without rework to the existing card schema and eval framework?

**Verdict (one line):** **Yes as a candidate generator, no as a card source.** The loop
produces materially better raw material than expected (specific, counterfactual,
auto-skips reviews), but `map` output is LLM-generated and carries the documented
factual-drift signature — it **cannot bypass `verify_cards.py`**, and verify needs one
tier-3 addition: **re-anchor every `evidence_pointer` line number by grep, never trust it.**

---

## What Paperclip is

CLI (`paperclip` 0.4.3, installed at `~/.local/bin/paperclip`, OAuth already authed) +
Python SDK (`import gxl_paperclip`) + a Claude Code skill at
`.claude/skills/paperclip/SKILL.md`. It is a virtual filesystem of full-text biomedical
literature: `/papers/` (PMC, bioRxiv, medRxiv, arXiv), `/fda/`, `/trials/`. This is a
**biomedical-literature backend, not a code/docs backend** — so tier-3 `source_repo`
becomes a paper DOI/doc_id and `evidence_pointer` becomes a paper line-anchor, not a
commit SHA. Skill must be loaded at session start (`/reload` or new session).

## What was run (reproducible)

Search area (user-chosen, load-bearing): **sparse multi-modal biological data** — the
exact phrasing from the roadmap's Sedona deployment target.

```bash
export PATH="$HOME/.local/bin:$PATH"
paperclip search -s pmc     "sparse multi-modal biological data integration" -n 8   # s_33b77262
paperclip search -s biorxiv "sparse multimodal single-cell data integration model" -n 8  # s_9d076012
paperclip map --from s_9d076012 "<schema-extraction prompt; see below>"             # m_c65c3605
paperclip head -100 /.gxl/map_m_c65c3605.txt    # full per-paper output lives in the SANDBOX
```

Map prompt (the search→map "extract each as a candidate card" step): instructed the
reader to return the single most **non-canonical, actionable** finding per paper as
labeled `TRIGGER_CONTEXT / CLAIM / EVIDENCE / ANTI_PATTERN`, and to emit
`SKIP: review-or-no-counterfactual-prior` for reviews or papers with no counterfactual
prior. PMC #5 ("Unsupervised Multi-Omics… Comprehensive Review") is the kind of paper the
SKIP rule exists for; the bioRxiv set was all method papers and none triggered SKIP.

## Schema-readiness: STRONG (7/7 specific, 0 review-summaries)

All 7 bioRxiv method papers yielded a specific, counterfactual prior with all four card
fields populated. Provenance doc_ids and DOIs:

| # | Paper / doc_id | DOI | One-line claim | Card type |
|---|---|---|---|---|
| 1 | MIRACLE `bio_5bd51f846d73` | 10.1101/2024.09.24.613833 | Use Ball-Tree equal-frequency partitioning (BTS), not simple random sampling, for rehearsal memory at low sampling ratios | sampling pitfall |
| 2 | Multigrate `bio_a30ad5cd6c8c` | 10.1101/2022.03.16.484643 | Modality-specific reconstruction losses (NB for raw RNA counts w/ per-batch dispersion; MSE for normalized protein & binarized peaks), not one uniform loss | **loss-fn selection** |
| 3 | MIDAS `bio_46f7077e6d8b` | 10.1101/2022.12.13.520262 | For diagonal mosaic integration (no paired cells), transfer from a paired reference atlas — de-novo training fails to align modalities | transfer-vs-scratch |
| 4 | SONATA `bio_c562cd797ad7` | 10.1101/2023.10.05.561049 | Diagonal integration on branching/cyclic manifolds yields biologically-wrong-but-geometrically-valid mappings **more often than correct ones**; needs an ambiguity diagnostic | **eval/correctness pitfall** |
| 5 | Matilda `bio_19cbff6f6c1d` | 10.1101/2022.06.01.494441 | Balance classes via in-loop VAE generative augmentation to the median class size (joint multi-task net), not external oversampling | imbalance handling |
| 6 | ConvNet-VAE `bio_e680c3dd7495` | 10.1101/2024.02.16.580655 | Add VAE depth via Conv1D layers (helps) not FC layers (hurts) for multimodal epigenomic data | **counterintuitive design** |
| 7 | UniVI `bio_54df40796fe3` | 10.1101/2025.02.28.640429 | Label-transfer F1 plateaus ~10% paired data but cross-modal **retrieval** (Recall@10/FOSCTTM) stays near chance — reporting only F1 masks under-constrained matching | **eval pitfall** |

SONATA (#4) and UniVI (#7) are the strongest — cautionary/eval priors a frontier agent
would plausibly miss. Multigrate (#2) is the bio analog of a tier-2 loss card and may be
**below the counterfactual bar** (the "use NB for count data" idiom is well known) — exactly
the over-keep risk flagged in the tier-2 finding. Decide via a both-branch check, not by feel.

## Provenance: HOLDS, but with the documented drift — this is the load-bearing finding

Two of the most quantitative claims were grep-verified against the real `content.lines`:

- **Multigrate (#2):** quoted loss-function text is **verbatim-correct**, but map cited
  `L21`; the actual line is **`L22`**. Line pointer off by one.
- **ConvNet-VAE (#6):** `ARI 0.81 vs 0.74` and "Conv1D helps / FC hurts" are
  **verbatim-correct** at L75, but map added a **"tri-modal training data"** qualifier the
  cited line does not support (those ARIs are the general embedding-quality comparison).

Both claims are substantively true; both carry a small **factual-drift artifact** (wrong
line number; invented qualifier). This is the same failure mode as
[[feedback-card-quality-discipline]] — sourced from papers instead of docs. **Conclusion:
map output is a candidate, never a finished card.**

## Field mapping (Paperclip → card schema)

Schema is `{id, trigger_context, claim, evidence_summary, evidence_pointer, anti_pattern,
source_repo, tags}` (the user's shorthand drops `evidence_summary`/`tags`; both are derivable).

| Card field | Source | Trust |
|---|---|---|
| `trigger_context`, `claim`, `anti_pattern` | map output | verify wording against doc |
| `evidence_summary` | map EVIDENCE line | verify; strip unsupported qualifiers |
| `evidence_pointer` | `citations.gxl.ai/papers/<doc_id>#L<n>` | **n MUST be grep-confirmed — do not trust map's line number** |
| `source_repo` | paper DOI / doc_id, e.g. `bioRxiv:10.1101/2024.02.16.580655` | verbatim from `meta.json` |
| `tags` | `["tier-3", <domain>, <method>]` | author |

## Roadmap — tier-3 ingestion via Paperclip

1. **Curation gate first** (the tier-2 lever: drop priors frontier models already nail).
   → *verify:* candidate survives a both-branch divergence check before staging. SONATA/UniVI
   pass on sight; re-check Multigrate-style "famous idiom" cards.
2. **Adapt `verify_cards.py` for paper sources.** Replace the `evidence_pointer` URL-fetch
   with `paperclip grep` over `content.lines`; **add a line-number re-anchoring step**.
   → *verify:* every staged tier-3 card's `#L` resolves to text containing the claim.
3. **Run the existing eval framework unchanged.** ~15 tier-3 positives + 5 distractors;
   frozen judge; `cards_tier3/` + own embedding index (same separability as tier-2:
   subdir + `tier-3` tag + `embeddings/corpus_tier3.npz`).
   → *verify:* abstention precision/recall ≳ 0.8 and bimodal score distribution reproduces
   (the tier-2 success bar).
4. **Hand-curate the first ~10 through the full verify loop before automating** — same
   discipline as tier-1/tier-2.

## Friction notes (save the next agent the rediscovery)

- `map` console/`results` output shows only the **first labeled field** per paper. The full
  structured answer is in the **sandbox** at `/.gxl/map_<id>.txt` — read it with
  `paperclip head -100 /.gxl/map_<id>.txt`. `paperclip cat <that path>` and `results --save`
  to a local path were both flaky in this run; `head` worked.
- `/.gxl/` is the Paperclip **sandbox** scratch, NOT the local `.gxl/` in the repo. Sandbox
  shell is restricted (no `rm`/`curl`/loops; `cat` of `/.gxl/` files failed, `head` worked).
- `map` ≈ 13s for 7 papers — fine for batch ingestion, too slow for the in-hook path (which
  is retrieval-only anyway).
- Every `search` **requires** `-s <source>` (`-s pmc` default, `-s biorxiv`, `-s fda`,
  `-s trials`). Searches without `-s` are rejected.

## Reproduce

```bash
export PATH="$HOME/.local/bin:$PATH"
paperclip search -s biorxiv "sparse multimodal single-cell data integration model" -n 8
paperclip map --from <search_id> "<schema-extraction prompt above>"
paperclip head -100 /.gxl/map_<map_id>.txt
# spot-verify a claim:
paperclip grep -i "<quoted phrase>" /papers/<doc_id>/content.lines
```

Run artifacts this pass: searches `s_33b77262` (pmc), `s_9d076012` (biorxiv); map `m_c65c3605`.
