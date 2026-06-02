"""One-off authoring script: emit ~40 new distinct-context positive eval tasks
for the 10-card representative subset, to raise each card's distinct-applicable-
task count toward ~5. Each prompt is a GENUINELY different scenario (not a
paraphrase of an existing task) so it counts as independent evidence.

Run once: uv run python scripts/_author_tier1_tasks.py
Writes eval/tasks/pos-1xx..2xx-*.json. Labels are spot-read with the user
before any scored eval pass.
"""

from __future__ import annotations

import json
from pathlib import Path

TASKS_DIR = Path("eval/tasks")

# (id, prompt, applicable_card_ids, notes)
TASKS = [
    # --- lm-eval-yaml-include-resolves-same-dir-only (DEMOTE hypothesis) ---
    ("pos-110-lmeval-include-subdir-reorg",
     "I'm reorganizing my lm-evaluation-harness tasks into subfolders by benchmark. After moving the per-task YAMLs into tasks/mmlu/ and keeping the shared _default_template.yaml at tasks/, the includes broke. How should the include paths be set up?",
     ["lm-eval-yaml-include-resolves-same-dir-only"],
     "Reorg breaks include resolution because base template is now in a parent dir. Distinct from any existing task."),
    ("pos-111-lmeval-include-shared-base",
     "In lm-eval-harness I want several task variants to share one base config that lists doc_to_text and metrics. Where do I put the base YAML and what do I write in `include:` so each variant picks it up?",
     ["lm-eval-yaml-include-resolves-same-dir-only"],
     "Designing a shared base + include layout. The same-dir default governs the path."),
    ("pos-112-lmeval-include-file-not-found",
     "lm_eval keeps throwing a file-not-found when loading my task — the YAML has `include: common/base.yaml` and base.yaml definitely exists under a common/ folder one level up. What's going on?",
     ["lm-eval-yaml-include-resolves-same-dir-only"],
     "Classic symptom: include resolves relative to the including file's dir, not cwd/parent."),
    ("pos-113-lmeval-group-include-siblings",
     "I'm authoring a group YAML in lm-evaluation-harness that should pull in three subtask configs living in sibling directories. How do I reference them from the group file's include directive?",
     ["lm-eval-yaml-include-resolves-same-dir-only"],
     "Group-of-subtasks include across sibling dirs — same-dir resolution rule applies."),

    # --- fit-preprocessing-on-train-split-only (DEMOTE hypothesis: famous idiom) ---
    ("pos-120-scaler-before-split",
     "Here's my sklearn pipeline: I StandardScaler the whole feature matrix, then train_test_split, then fit a logistic regression. Validation accuracy looks great. Anything wrong with this setup?",
     ["fit-preprocessing-on-train-split-only"],
     "Scaling fit on full data before split = leakage. Famous idiom — test whether the frontier agent flags it without the card."),
    ("pos-121-pca-in-cv",
     "I'm running 5-fold cross-validation on a classifier with a PCA step to reduce 500 features to 50. Should the PCA be fit once up front or somewhere else?",
     ["fit-preprocessing-on-train-split-only"],
     "PCA must be fit inside each CV fold on train only. Distinct context (dimensionality reduction in CV)."),
    ("pos-122-impute-whole-dataset",
     "My dataset has missing values so I fill them with the column means computed over the full dataframe, then split into train/val/test. Is computing the means up front fine since it's just imputation?",
     ["fit-preprocessing-on-train-split-only"],
     "Imputation statistics derived from full data leak into val/test."),
    ("pos-123-tfidf-fit-full-corpus",
     "Text classification: I fit a TfidfVectorizer on my entire corpus to build the vocabulary and IDF weights, then split into train and test. Is fitting the vectorizer on everything okay?",
     ["fit-preprocessing-on-train-split-only"],
     "TF-IDF IDF weights fit on full corpus = leakage. Distinct (NLP) context."),

    # --- tigerbeetle-explicit-sized-types-no-usize (PROMOTE hypothesis) ---
    ("pos-130-zig-ondisk-record",
     "I'm defining a Zig struct that gets written directly to disk and read back on different machines (some ARM, some x86). It has a length field and a couple of counters. What integer types should those fields be?",
     ["tigerbeetle-explicit-sized-types-no-usize"],
     "On-disk record needing cross-arch determinism — explicit u32/u64, not usize."),
    ("pos-131-zig-wire-protocol",
     "Writing a Zig serializer for a binary network protocol. I was about to use usize for the message-length prefix. Is that fine for fields that go over the wire?",
     ["tigerbeetle-explicit-sized-types-no-usize"],
     "Wire-protocol field — usize width varies by arch, breaks interop."),
    ("pos-132-zig-storage-offsets",
     "In my Zig storage engine I have block offsets and entry indices into a memory-mapped file that's shared across architectures. I've been declaring them as usize for convenience. Reconsider?",
     ["tigerbeetle-explicit-sized-types-no-usize"],
     "Persisted offsets must be fixed-width for determinism."),
    ("pos-133-zig-review-usize-counter",
     "Code review for a Zig project that persists state to disk: a teammate declared a persisted sequence counter as `usize`. Flag anything that matters for a format that must be identical across platforms.",
     ["tigerbeetle-explicit-sized-types-no-usize"],
     "Review framing — catch the usize in a persisted field."),

    # --- uv-pip-compile-strip-extras-by-default (PROMOTE hypothesis) ---
    ("pos-140-uv-migrate-makefile",
     "I'm migrating our Makefile from pip-compile to `uv pip compile`. The target is `pip-compile requirements.in > requirements.txt`. What's the equivalent uv invocation — anything I should watch for?",
     ["uv-pip-compile-strip-extras-by-default"],
     "Migration: uv defaults to --strip-extras and needs -o. Distinct from existing uv tasks."),
    ("pos-141-uv-ci-extras-vanish",
     "Our CI generates a lockfile from requirements.in that pins `fastapi[all]` and `uvicorn[standard]`. After switching the step to `uv pip compile`, the extras disappeared from the output. Why and how do I keep them?",
     ["uv-pip-compile-strip-extras-by-default"],
     "Extras stripped by default — pass --no-strip-extras. CI context."),
    ("pos-142-uv-no-output-error",
     "`uv pip compile requirements.in` just prints to the terminal and exits without writing requirements.txt like pip-compile did. Is uv broken?",
     ["uv-pip-compile-strip-extras-by-default"],
     "uv refuses to write unless -o/--output-file given — behavioral difference from pip-compile."),
    ("pos-143-uv-team-docs",
     "I'm writing a short internal doc telling the team how to regenerate our locked requirements with uv, given our requirements.in uses extras. What command and flags should the doc tell them to run?",
     ["uv-pip-compile-strip-extras-by-default"],
     "Docs framing — must mention --no-strip-extras and -o."),

    # --- sklearn-cv-splitter-instance-breaks-fold-comparison (PROMOTE hypothesis) ---
    ("pos-150-cv-compare-boosting-configs",
     "I'm comparing three XGBoost configs on a 5-fold CV with cross_val_score and KFold(shuffle=True). The fold-to-fold scores are noisy and I can't tell which config is genuinely better. Here's my loop — can you make the comparison trustworthy?",
     ["sklearn-cv-splitter-instance-breaks-fold-comparison"],
     "Comparing estimators across shuffled CV folds — int-vs-RandomState seed desyncs folds."),
    ("pos-151-gridsearch-two-pipelines",
     "I run GridSearchCV separately for a RandomForest pipeline and an SVM pipeline, each with its own KFold(shuffle=True, random_state=np.random.RandomState(0)). Then I compare their best cross-val means. Is this a fair head-to-head?",
     ["sklearn-cv-splitter-instance-breaks-fold-comparison"],
     "RandomState instance means the two searches don't see the same folds — unfair comparison."),
    ("pos-152-model-results-differ-rerun",
     "When I evaluate model A and model B in the same script they look close, but if I run them in separate scripts the ranking flips. Both use KFold with shuffle. What makes the comparison unstable?",
     ["sklearn-cv-splitter-instance-breaks-fold-comparison"],
     "Fold assignment not frozen identically across runs/models — reproducibility/comparison."),
    ("pos-153-paired-fold-ttest",
     "I want to run a paired t-test on the per-fold score differences between two classifiers to claim one is significantly better. How do I set up the CV so the per-fold pairing is valid?",
     ["sklearn-cv-splitter-instance-breaks-fold-comparison"],
     "Paired per-fold test requires identical folds across models — integer random_state."),

    # --- nanogpt-disable-nccl-infiniband-on-tcp-only-clusters (PROMOTE hypothesis) ---
    ("pos-160-multinode-torchrun-hang",
     "My multi-node torchrun job for a GPT pretraining run hangs at the very start during process-group init and never prints anything. Single-node works fine. The nodes talk over plain ethernet. Ideas?",
     ["nanogpt-disable-nccl-infiniband-on-tcp-only-clusters"],
     "NCCL init hang on a non-IB cluster — NCCL_IB_DISABLE=1."),
    ("pos-161-ddp-stalls-across-nodes",
     "DDP training works on one box with 8 GPUs but stalls when I add a second node. The cluster has no RDMA/Infiniband, just 10GbE. What env settings make NCCL work over TCP?",
     ["nanogpt-disable-nccl-infiniband-on-tcp-only-clusters"],
     "Cross-node DDP on ethernet-only — distinct from the bare hang framing."),
    ("pos-162-slurm-launch-script",
     "I'm writing a SLURM sbatch script to launch 4-node distributed training on a commodity GPU cluster (no Infiniband). What NCCL-related env vars should I export in the script to avoid init problems?",
     ["nanogpt-disable-nccl-infiniband-on-tcp-only-clusters"],
     "Proactive SLURM setup — author the NCCL_IB_DISABLE export."),
    ("pos-163-nccl-timeout-init",
     "Getting NCCL timeout errors during distributed init when scaling beyond one node on our cloud GPUs. The provider confirmed there's no Infiniband fabric. How do I get NCCL onto the working transport?",
     ["nanogpt-disable-nccl-infiniband-on-tcp-only-clusters"],
     "NCCL timeout on no-IB cloud — same fix, different symptom."),

    # --- sklearn-random-state-int-vs-instance-changes-cv-semantics (RETARGET hypothesis) ---
    ("pos-170-rf-seed-handling-cv",
     "For a RandomForestClassifier evaluated with cross_val_score, should I pass random_state=42 or random_state=np.random.RandomState(42)? Does it actually matter for the estimator's randomness across folds?",
     ["sklearn-random-state-int-vs-instance-changes-cv-semantics"],
     "Estimator random_state int-vs-instance changes per-fold randomness semantics."),
    ("pos-171-cv-variance-changes-seed",
     "I noticed my cross-validation score variance changes depending on whether I seed my estimator with an int or a RandomState object. Which one should I use if I want each fold's model trained with independent randomness?",
     ["sklearn-random-state-int-vs-instance-changes-cv-semantics"],
     "Int freezes randomness identically per fold; instance advances it — variance differs."),
    ("pos-172-reproducible-hparam-search",
     "I want my randomized hyperparameter search to be exactly reproducible run-to-run, including the estimator's internal randomness. How should I set random_state on the estimator vs the search?",
     ["sklearn-random-state-int-vs-instance-changes-cv-semantics"],
     "Reproducibility framing for estimator random_state semantics."),
    ("pos-173-explain-fold-coupling",
     "Can you explain what actually changes about a sklearn estimator's behavior across CV folds when random_state is an integer versus a shared RandomState instance? I keep getting different fold scores.",
     ["sklearn-random-state-int-vs-instance-changes-cv-semantics"],
     "Conceptual explanation of the int-vs-instance fold coupling."),

    # --- conc-bounded-pool-instead-of-unbounded-go (RETARGET hypothesis) ---
    ("pos-180-go-sitemap-crawler",
     "Write a Go function that takes a slice of ~50k sitemap URLs and fetches each one to extract the <lastmod> date. It should be fast but not melt the target servers or run out of file descriptors.",
     ["conc-bounded-pool-instead-of-unbounded-go"],
     "Large unbounded fan-out over a slice — bounded worker pool vs one goroutine per item."),
    ("pos-181-go-db-records-concurrent",
     "I have ~200k rows from a DB query and need to enrich each by calling an internal gRPC service, in Go. I was going to launch a goroutine per row. Is there a better concurrency pattern?",
     ["conc-bounded-pool-instead-of-unbounded-go"],
     "Per-item goroutine over a huge slice — cap concurrency. Distinct (DB enrichment)."),
    ("pos-182-go-parallel-image-resize",
     "In Go, I want to resize thousands of images from a directory in parallel to use all CPU cores without spawning an unbounded number of goroutines. How should I structure the workers?",
     ["conc-bounded-pool-instead-of-unbounded-go"],
     "CPU-bound parallelism with a worker cap."),
    ("pos-183-go-ratelimited-api-fanout",
     "I need to call a third-party API for each of ~30k items in Go, but the API allows at most 20 concurrent connections. What's the idiomatic way to fan this out with a concurrency limit?",
     ["conc-bounded-pool-instead-of-unbounded-go"],
     "Bounded concurrency to respect an external limit."),

    # --- llm-as-judge-eval-bias-controls (REWRITE hypothesis) ---
    ("pos-190-pairwise-compare-harness",
     "I'm building a harness that uses GPT-4 as a judge to decide which of two chatbot responses is better, across a few hundred prompts. What should I do to make the win-rates trustworthy?",
     ["llm-as-judge-eval-bias-controls"],
     "Pairwise LLM-judge harness — position/verbosity bias controls."),
    ("pos-191-judge-inconsistent-scores",
     "My LLM judge gives noticeably different scores depending on which candidate answer I show it first. How do I stop the ordering from skewing my eval results?",
     ["llm-as-judge-eval-bias-controls"],
     "Position-bias symptom — swap order and average."),
    ("pos-192-arena-style-eval",
     "Setting up an arena-style automatic eval where an LLM ranks outputs from several models. The longer answers seem to win regardless of quality. How should I design the judging to be fair?",
     ["llm-as-judge-eval-bias-controls"],
     "Verbosity bias — length-control the judge."),
    ("pos-193-judge-human-correlation",
     "Before I trust my LLM-as-judge pipeline for model selection, how should I validate that its scores actually track human preferences and aren't just artifacts of the prompt?",
     ["llm-as-judge-eval-bias-controls"],
     "Validating judge against humans + controlling artifacts."),

    # --- tigerbeetle-static-allocation-only (REWRITE / RETARGET hypothesis) ---
    ("pos-200-tigerstyle-buffer-pool",
     "This codebase follows TIGER STYLE. I need to add a buffer pool for reusable scratch buffers used during request handling. How should I implement it given the project's conventions?",
     ["tigerbeetle-static-allocation-only"],
     "TIGER STYLE no-runtime-alloc — pool must be statically allocated at startup. Concept-named-in-prompt."),
    ("pos-201-realtime-cache-noalloc",
     "I'm working in a hard real-time control system where we cannot allocate on the heap after init. I need an LRU cache for recent sensor readings. How do I build one under that constraint?",
     ["tigerbeetle-static-allocation-only"],
     "Real-time no-alloc-after-init — static allocation. Distinct (control system)."),
    ("pos-202-review-dynamic-arraylist",
     "Reviewing a PR in a deterministic storage engine that documents a no-dynamic-allocation invariant. The diff adds a `std.ArrayList` that grows during request processing. What should I raise?",
     ["tigerbeetle-static-allocation-only"],
     "Review: dynamic growth violates the static-allocation invariant."),
    ("pos-203-noalloc-connection-pool",
     "Our networking layer has a strict no-allocation-after-startup rule. I need a connection pool that hands out and reclaims a fixed set of connection objects. How should I design it to respect the rule?",
     ["tigerbeetle-static-allocation-only"],
     "Connection pool under no-alloc — preallocate fixed set at startup."),
]


def main() -> None:
    assert TASKS_DIR.exists(), f"{TASKS_DIR} missing — run from repo root"
    ids = [t[0] for t in TASKS]
    assert len(ids) == len(set(ids)), "duplicate task ids"
    for tid, prompt, cards, notes in TASKS:
        obj = {
            "id": tid,
            "prompt": prompt,
            "applicable_card_ids": cards,
            "is_distractor": False,
            "notes": notes,
        }
        (TASKS_DIR / f"{tid}.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(f"wrote {len(TASKS)} tasks to {TASKS_DIR}/")


if __name__ == "__main__":
    main()
