# Tier-3 thin slice — single-cell multi-modal integration (2026-06-02)

**Goal (user directive):** apply the validated tier-2 recipe — *not* a full 50-card
build — to one biology sub-area. Hand-curate ~10–15 cards from Paperclip sources
through an adapted `verify_cards.py` (the only new engineering: grep `content.lines`,
re-anchor every `#L`), then run the **frozen** baseline-vs-judge eval on the slice's
own bio tasks. Outcome target: three domains, two source types, every shown card with
verified provenance.

**Result (one line):** The design travels to a third domain (scientific priors from
biomedical papers) with `counterfactual.py` frozen — perfect abstention (1.00/1.00),
zero false negatives, distractor divergence cut 0.24→0.09, bimodal distribution and
no-threshold-tuning conclusion both reproduce, and the concept-named failure mode does
**not** recur. Provenance held on all 11 shipped cards. The new failure surface is the
*verifier*, not the judge.

---

## What shipped

- **`cards_tier3/`** — 11 cards, sub-area = **single-cell multi-modal integration**
  (diagonal/mosaic integration, partial-pairing, OT alignment, batch-correction
  pitfalls, scIB metric-gaming, cross-omics label transfer, denoised-correlation
  statistics, epigenomic VAE architecture). Source type = **bioRxiv full-text papers**
  (tier-1 = code/GitHub, tier-2 = framework docs). Every card tagged `tier-3`;
  `source_repo = bioRxiv:<DOI>`; `evidence_pointer = citations.gxl.ai/papers/<doc_id>#L<n>`.
- **`embeddings/corpus_tier3.npz`** — own index (11×1536), gitignored; separability
  mechanism identical to tier-2 (subdir + `tier-3` tag + own index).
- **`eval/tasks_tier3/`** — 12 positives + 5 distractors. `sc-pos-012` is the
  concept-named probe (names "artificial integrations") — the tier-3 analog of
  tier-2 `ml-pos-015` / tier-1 `pos-016`.
- **`scripts/verify_cards.py`** — adapted for paper sources (below).
- **`tests/test_verify_reanchor.py`** — 6 tests for the new re-anchoring logic.
  Suite: **77 passing** (71 prior + 6).

### The 11 cards (id | DOI | re-anchored pointer)

| Card | DOI | Pointer | Verdict |
|---|---|---|---|
| diagonal-integration-needs-ambiguity-diagnostic | 10.1101/2023.10.05.561049 | bio_c562cd797ad7#L20 | faithful |
| partial-pairing-anchor-threshold-collapse | 10.1101/2025.02.28.640429 | bio_54df40796fe3#L128 | faithful |
| dont-scale-features-before-sc-integration | 10.1101/2020.05.22.111161 | bio_6b86d8f86dcb#L45 | faithful |
| co-clustering-not-biological-equivalence | 10.1101/2021.11.15.468733 | bio_6ffb76676c15#L37 | faithful |
| scib-bio-conservation-masks-intra-celltype-loss | 10.1101/2024.12.09.627450 | bio_aa8960656cfd#L37 | faithful |
| semisupervised-head-hurts-crossomics-transfer | 10.1101/2024.02.01.578507 | bio_e8e2e8b66f2d#L54 | faithful |
| unsupervised-alignment-tune-on-loss-not-foscttm | 10.1101/2024.10.30.621072 | bio_5fb1a7d37bc6#L51 | faithful |
| gw-ot-small-epsilon-needs-log-sinkhorn | 10.1101/2020.04.28.066787 | bio_00f00c576ded#L43 | faithful |
| in-loop-generative-augmentation-for-rare-celltypes | 10.1101/2022.06.01.494441 | bio_19cbff6f6c1d#L38 | faithful |
| correlate-posterior-samples-not-denoised-point-estimates | 10.1101/2020.05.08.083337 | bio_e20bbc047062#L64 | faithful |
| conv1d-inductive-bias-for-epigenomic-vae | 10.1101/2024.02.16.580655 | bio_e680c3dd7495#L18 | faithful |

All 11 verdicts `faithful-paraphrase`, 0 `unsupported`, 0 `inferred` shipped — same
"ship zero inferred" bar as tier-2.

---

## The one new engineering piece: paper-source verify + re-anchor

`verify_cards.py` gained a paper-source mode, detected by the pointer scheme
`citations.gxl.ai/papers/<doc_id>#L<n>` (the GitHub-raw httpx path for tier-1/2 is
untouched):

1. **Read** — instead of httpx, `fetch_paper(doc_id)` shells `paperclip grep -n "."
   /papers/<doc_id>/content.lines`, which returns the whole paper line-numbered
   (`L<n>:` prefixes), cached on disk. (`paperclip cat` paginates with a header — unusable.)
2. **Verify** — the same strict classification prompt (verbatim / faithful /
   inferred / unsupported) runs against the full paper text.
3. **Re-anchor** — `reanchor(doc, doc_quote)` finds the L-number whose line actually
   contains the verifier's quote and rewrites `#L`. **The model's line number is never
   trusted** — this is the tier-3 provenance correction the eval doc demanded.

**Re-anchoring is not cosmetic — it caught real errors:**
- `conv1d` first anchored to **L12 (abstract background)** via an incidental
  word-overlap; the actual "convolution over ordered feature space … more appropriate
  inference bias than fully-connected" claim is at **L18**. The first-occurrence
  heuristic was a genuine bug; the function now scores lines by **longest contiguous
  quote overlap** (ties → more windows → earliest), which lands L18.
- `semisupervised` moved from the abstract summary (L13) to the specific results
  sentence (L54); `correlate-posterior` moved L165 → L64 (a cleaner supporting line);
  `in-loop` L38 → L31.
- A latent trap surfaced: `verify_cards.py` called `load_dotenv` at *module load*, so
  importing it in a test polluted `os.environ` and broke `test_hook_e2e` — the exact
  bug the handoff records for `runner.py`. Fixed the same way (moved into `main()`).

---

## Curation log — candidates dropped (the tier-2 lever in action)

Paperclip `search → map` produced ~21 candidate priors across single-cell multimodal
integration; curated to 11 by judgment + verification:

- **Multigrate** (NB loss for raw counts) — dropped at curation: the canonical
  "famous idiom" over-keep the tier-2 finding warned about; a frontier model already
  reaches for NB on count data.
- **scJoint** (binarize inputs to 0/1) — dropped: directly **conflicts** with the
  cross-omics benchmark (`semisupervised` paper) finding that binarization usually
  hurts. Shipping a contested prior would muddy the eval.
- **UniVI "retrieval near chance"** (the eval-doc candidate) — the claim was **drift**:
  the paper reports the *opposite* (low FOSCTTM 0.02–0.05, highest Recall@10). Dropped
  the drifted claim; kept the *same paper's* real, stronger prior — the partial-pairing
  **anchor-threshold collapse** (L128).
- **SONATA "more often than correct"** — softened to the supported "widespread across
  all mainstream methods" (the stronger phrasing was map drift).
- **mosaic-integration-needs-explicit-alignment (MIDAS)** — built, verified, then
  **dropped from the shipped set**: it could not pass the strict verifier as an
  *actionable* prior (see below). 12 drafted → 11 shipped.
- Niche/single-tool recipes never drafted: Conos+Pagoda2, SCOT+ α-tuning, biscot
  global-GMM-init, GeoAdvAE correspondence matrix, MultiGAI KL schedule, Kanade,
  JIND-Multi, ADTnorm/MMoCHi landmark registration, totalVI background boundary, MIRACLE.

---

## Honest finding: the failure surface moved to the *verifier*

Tier-1 had over-skip; tier-2 had over-keep of famous idioms — both *judge* behaviors.
Tier-3's new tension is in the **verifier**: scientific-paper priors generalize a
*specific empirical result* into an actionable instruction, and the frozen
tier-1/2-calibrated verifier flags that generalization as `inferred-beyond-source`.

`mosaic-integration-needs-explicit-alignment` is the clean example. The paper verbatim
states scVAEIT/scMoMaT/StabMap "are not capable of aligning modalities or correcting
batches." Turning that into "prefer a method that does both" is a sound, mild
inference — but the verifier flagged the prescription itself across three rewrites
("prescriptive guidance not in the doc," "general class statement from 3 methods").
The only verifier-faithful version was a descriptive paper-summary, which is a useless
card. Per the card-quality discipline (a confidently-over-stated card is worse than no
card; tier-2 shipped zero inferred), it was **dropped, not softened into uselessness**.

This is the tier-3 analog of the tier-2 lesson: the instrument generalizes, and the
lever is what you let through it. For docs/code (tier-1/2) the source *states the rule*;
for papers (tier-3) the source *reports a result* and the prior is a generalization —
so a slice of legitimate priors will land just past the strict verifier's bar. The
recipe holds; the cost is a slightly higher curation drop rate on paper sources.

---

## Eval results — frozen baseline vs judge (counterfactual.py UNCHANGED)

cards=11, tasks=17 (12 pos / 5 dist), k=3. agent=Sonnet 4.5, divergence judge=Opus 4.7,
quality judge=Sonnet 4.6.

| Metric | Tier-3 Baseline | **Tier-3 Judge** | (tier-2 judge ref) |
|---|---|---|---|
| abstention_precision | 0.00 | **1.00** | 1.00 |
| abstention_recall | 0.00 | **1.00** | 1.00 |
| label_overlap_rate | 1.00 | **1.00** | 1.00 |
| mean_div_positive | 0.742 | **0.729** | 0.537 |
| mean_div_distractor | 0.24 | **0.09** | 0.00 |
| surfacing_precision | 0.576 | **0.534** | 0.415 |
| n_with_surfaced | 17/17 | 12/17 | 15/20 |
| n_failed | 0 | 0 | 0 |

Pass IDs: baseline `2026-06-02T08-27-16Z__8212662c`, judge `2026-06-02T08-32-17Z__09f05cfc`
(transcripts in `eval/results/<id>/`).

**Success criteria — all hold:**
- abstention precision/recall ≳ 0.8 → **1.00 / 1.00** (judge abstained on all 5
  distractors, surfaced a card on all 12 positives).
- mean_div_positive preserved → **0.729 ≈ baseline 0.742** (flat, not raised — see below).
- mean_div_distractor low → **0.09**, judge cut it from the baseline's 0.24.
- Bonus: label_overlap 1.00 → **zero false negatives**.

**Bimodal distribution reproduces.** 51 judge predictions: 59% ≤0.2, 4% in 0.2–0.5,
6% in 0.5–0.8, 31% ≥0.8 — same bimodal shape as tier-1 (68/24) and tier-2 (60/30).
Threshold tuning is not the lever in tier-3 either.

**Concept-named probe (`sc-pos-012`) — failure mode does NOT recur.** The prompt names
"artificial integrations"; the judge KEPT the diagonal-integration card (surfaced=1,
observed divergence 0.70). Naming the concept did not fool the judge — same as tier-2,
unlike tier-1's pos-016/018.

**Why positive divergence is preserved-flat rather than lifted (the honest read).**
Tier-2's judge *raised* positive divergence (0.393→0.537) by pruning noisy bleed-over
cards. Here the **baseline positive divergence is already high (0.742)** because the
curated cards are strongly counterfactual even inside a noisy 3-card block — so there's
little headroom for pruning to add. The judge's value in tier-3 shows up instead as
**perfect abstention + crushing distractor divergence (0.24→0.09)**.

**Folded-in curation gate (per the session decision) — clean.** Per-card observed
divergence on positives: every one of the 11 cards moved the agent **≥0.40** (range
0.40–0.95; lowest `in-loop-augmentation` 0.40, `conv1d` 0.55). **No below-bar /
frontier-nailed card** — the inverse of the tier-2 over-keep mode. Up-front curation
(dropping Multigrate's NB-for-counts and the other famous idioms) removed the over-keep
cases *before* the eval, so the surviving corpus has no redundant-for-frontier card. The
both-branch eval confirms the curation rather than needing a separate gate.

---

## Reproduce

```bash
export PATH="$HOME/.local/bin:$PATH"   # paperclip
# rebuild the gitignored index
AGENTIC_INSIGHTS_EMBED_INDEX=embeddings/corpus_tier3.npz \
  uv run python scripts/build_embeddings.py --cards-dir cards_tier3 --output embeddings/corpus_tier3.npz
# verify + re-anchor (paper-source mode; --apply rewrites drift and pointers)
uv run python scripts/verify_cards.py --cards-dir cards_tier3 --reports-dir verification_reports_tier3 [--apply]
# scored eval
AGENTIC_INSIGHTS_EMBED_INDEX=embeddings/corpus_tier3.npz \
  uv run python eval/runner.py --cards-dir cards_tier3 --tasks-dir eval/tasks_tier3 [--use-judge]
```
