# Reproducing DSWorld with public tabular transitions

![Measured transition accuracy and routed-search results](images/result-summary.svg)

DSWorld asks whether a learned model of data-science execution can replace selected
real operations without breaking the search for a good solution. The paper reports
an average transition score of **0.781** versus **0.576** for o4-mini (+35.6%) and
roughly **3–6×** faster search-based inference while largely preserving downstream
quality. This reproduction tests the same directions at smaller public scale.

**Verdict: partially reproduced.** Across six dataset-disjoint splits, a compact
structured predictor averaged **0.735 field accuracy**, versus **0.530** for a
prompt-only open Qwen2.5-0.5B baseline and **0.722** for empirical lookup. A
cost-aware router executing 15% of top-ranked candidates plus periodic checks
averaged **2.18× measured speedup**, **99.20% best-validation-score retention**, and
**66.7% fewer real executions** across four splits. The directions align, but the
speedup is below the paper's 3–6× range, and a random-forest operation-family
holdout reversed aggregate accuracy (0.511 structured vs 0.583 prompt-only).

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/notebooks/dsworld_reproduction.py)

Exact Molab URL: https://molab.marimo.io/github/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/notebooks/dsworld_reproduction.py

## What was tested

The paper's state constructor, LLM simulator, compiler, and router were replaced by
a bounded analogue that can be executed entirely from public resources:

| Component | Bounded implementation |
|---|---|
| Environment | Eight OpenML classification datasets, capped at 1,800 rows |
| Transition | Structured before-state + preprocessing/model action → schema size, validation score/bin, runtime bin, failure/error |
| Corpus | 72 deterministic actions per dataset; 576 executed transitions per normal run; 12.5% intentionally invalid |
| Split | Six datasets for training, two entirely held out; six deterministic split seeds reported |
| Structured model | Random-forest classifiers per categorical field plus a score regressor; dataset identity excluded |
| Prompt control | Zero-shot Qwen2.5-0.5B-Instruct; 80 held-out prompts, greedy decoding, strict JSON parsing |
| Simple control | Empirical lookup keyed by operation attributes |
| Search | Matched 30-candidate workflow search, all-real versus predicted ranking with real verification |

This is not a reconstruction of DSWorld-8K, Qwen3-8B post-training, reflective
GRPO, MLE-Bench Lite, or the authors' unavailable transition schema. It tests the
selected mechanism rather than silently substituting a toy classification claim:
every corpus label and search score comes from a real sklearn workflow execution.

## Implementation

The consequential path is in `reproduce.py`. Rank 0 downloads the OpenML datasets,
executes the transition corpus, trains field-specific models without dataset IDs,
and performs matched search. Four distributed workers each load an open prompt
model on one GPU and evaluate a disjoint prompt shard. All evidence is printed as
terminal JSON because local OpenResearch run logs are the evidence channel.

An action specifies imputation, scaling, feature selection, model family, and
complexity. Successful actions fit a real train/test pipeline; invalid actions
exercise parameter, missing-column, and selector failures. Runtime bins are
derived from the run's successful-transition quantiles. Search includes predictor
time, real execution time, and periodic verification time.

The first complete implementation called two 240-tree ensembles once per candidate,
making routing slower despite 58% fewer executions. The batched-router branch
transformed and predicted all candidates in one call. That implementation change
moved the identical 30% route from **0.364×** to **1.689×** measured speedup and is
retained in the public code.

## Transition evidence

The primary aggregate is the unweighted mean accuracy over failure state, error
type, post-operation feature count, score bin, and runtime bin. Continuous score
RMSE, failure Brier/ECE, and invalid-transition rate are reported separately.

| Evaluation | Structured | Prompt-only 0.5B | Lookup | Assessment |
|---|---:|---:|---:|---|
| Six dataset-disjoint splits, mean field accuracy | **0.735** | 0.530 | 0.722 | Aligned; +38.8% relative over prompt |
| Seed 17 score RMSE | **0.140** | 0.329 | 0.087 | Structured beats prompt; lookup best |
| Seed 17 runtime-bin accuracy | **0.965** | 0.150 | 0.951 | Aligned |
| Seed 17 failure accuracy | **1.000** | 0.913 | **1.000** | Aligned vs prompt; tied lookup |
| Seed 17 post-schema accuracy | **0.222** | 0.000 | 0.014 | Aligned |
| SVC family holdout, mean field accuracy | **0.528** | 0.492 | 0.405 | Weakly aligned |
| Random-forest family holdout, mean field accuracy | 0.511 | **0.583** | 0.367 | Divergent aggregate |

Across the six dataset splits, structured failure Brier scores stayed below
0.0008 and invalid-transition rate was zero. Prompt-only invalid-transition rate
ranged from 0.455 to 1.000 on five nontrivial splits; its calibration was poor.
The structured predictor did not dominate every field: score-bin accuracy was
especially weak on seed 17 (0.167 vs 0.825 prompt), even while its continuous
score RMSE was far better.

The stronger Qwen2.5-1.5B control returned many JSON `null` fields. A null-safe
parser mapped them to explicit defaults and counted them against the model. Two
independent runs matched at 0.163 mean field accuracy versus 0.668 structured.
Because the smaller model followed the format much better, the 0.5B result is the
primary prompt comparison; the 1.5B run is an instruction-following stress test,
not evidence that parameter count intrinsically hurts prediction.

## Routing evidence

The promoted router executes the top 15% predicted candidates and every fifth
candidate as a verification check. All-real and routed searches independently
execute their selected workflows; no cached all-real results leak into routing.

| Split seed | Held-out datasets | Speedup | Best-score retention | Real execution reduction |
|---:|---|---:|---:|---:|
| 17 | australian, breast-w | 2.111× | 98.75% | 70.0% |
| 31 | wdbc, iris | 1.952× | 100.36% | 66.7% |
| 47 | iris, spambase | 2.450× | 99.88% | 65.0% |
| 73 | iris, credit-g | 2.192× | 97.79% | 65.0% |
| **Mean** | — | **2.176×** | **99.20%** | **66.7%** |

The 30%, 45%, and 60% execution settings produced 1.689×, 1.312×, and 1.186×
speedups on seed 17, all with at least 100% measured retention. The 15% setting
was faster but exposed the hardest quality case: credit-g retained 95.59% of its
all-real best score. The selected claim—less wall time with near-baseline quality—
is aligned in this setup. The paper's 3–6× magnitude is not: operations here take
fractions of a second, so predictor and Python overhead are a much larger share.

## Claim-by-claim assessment

| Claim | Paper result | Observed result | Assessment |
|---|---|---|---|
| Structured transition prediction beats prompt-only LLM | DSWorld 0.781 vs o4-mini 0.576; +35.6% average | Six-split mean 0.735 vs 0.530; +38.8% relative. SVC holdout aligned; RF holdout aggregate diverged. | **Partially aligned** under the substituted schema and open baselines |
| Cost-aware routing accelerates search while preserving quality | Roughly 3–6× inference speedup | 15% router 2.176× mean, 99.20% retention, 66.7% fewer executions | **Aligned in direction, below reported magnitude** |

The paper and observed numbers must not be directly equated: their tasks, models,
corpora, metrics, and workload costs differ. This run shows that the mechanism can
work on public tabular workflows; it does not estimate DSWorld's full benchmark
performance.

## Compute and provenance

All formal work used the configured **Kubernetes** cluster. Each successful job
allocated four **NVIDIA RTX PRO 6000 Blackwell** GPUs for sharded prompt inference;
peak concurrent allocation was **16 GPUs**. Actual elapsed wall time from the first
Kubernetes submission through the final terminal evidence run was **0.837021 hours**.
There were 14 successful terminal runs, four diagnostic failures, and five early
cancellations of overlapping variants. Failed startup branches produced no metrics.

Important lineage:

- [Blackwell-compatible reference](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/blackwell-cuda-image)
- [Batched routing implementation](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/batched-router-inference)
- [Promoted 15% route](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-execute-15-percent)
- [Seed-47 robustness result](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-15-split-seed-47)
- [SVC family holdout](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/svc-operation-family-holdout)
- [Random-forest family holdout](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/random-forest-operation-family-holdout)
- [Qwen2.5-1.5B null-safe control](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/qwen-1-5b-null-safe-parser)

The public notebook is self-contained and opens with these already-produced
measurements; rerunning expensive experiments is optional and not required to see
the evidence.

## What full reproduction still needs

A full-scale reproduction needs the authors' exact state schema and code, the
DSWorld-8K corpus, matched Qwen3-8B SFT/GRPO and reflective optimization, the
Predict-before-Execute and MLE-Bench Lite protocols, and genuinely expensive agent
workloads. More operation-family holdouts and confidence-aware routing would clarify
whether the random-forest reversal is sparse-sample variance or a systematic
generalization limit. Until then, the evidence supports a useful bounded mechanism,
not the paper's complete system or headline speed magnitude.
