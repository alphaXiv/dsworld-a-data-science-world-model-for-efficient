# DSWorld: a bounded public reproduction

![Observed transition accuracy and aggressive-routing speedup](images/claim_summary.svg)

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/notebooks/dsworld_reproduction.py)

Exact Molab URL: https://molab.marimo.io/github/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/notebooks/dsworld_reproduction.py

Can a model of a data-science environment predict what an operation will do, then safely substitute that prediction for selected real executions? DSWorld answers yes using an 8K transition corpus, a Qwen3-8B simulator, a router, and reflective reinforcement learning. This reproduction isolates the same two measurable ideas with public data and bounded classical workflows.

**Assessment: partially reproduced.** Structured prediction beat prompt-only Qwen overall on dataset-disjoint transitions, and routed search was faster while retaining near-baseline best validation score. The strongest routed policy averaged 2.176× rather than the paper's 3–6× inference speedup, empirical lookup remained competitive, and unseen operation families exposed uneven schema/runtime transfer.

## Claims and results

| Claim | Paper result | Observed result | Assessment |
|---|---:|---:|---|
| Structured transition prediction beats a prompt-only LLM | DSWorld average 0.781 vs o4-mini 0.576, reported +35.6% | Across six dataset-disjoint seeds, mean field accuracy 0.735 structured vs 0.530 Qwen2.5-0.5B (+38.8% relative); lookup 0.722 | **Aligned overall, with caveats.** Metrics/models differ, and structured did not win every field or split/control. |
| Cost-aware routing accelerates search and preserves quality | Approximately 3–6× search-inference acceleration with competitive performance | 15% policy: 2.176× mean speedup, 99.20% mean best-score retention, 66.7% fewer real executions across four seeds | **Partially aligned.** Direction and quality retention hold; speedup magnitude is lower. |

The paper values above come from its Table 1 and inference analysis. The observed field-accuracy aggregate is the unweighted mean of failure, error type, post-operation feature count, validation-score bin, and runtime-bin accuracy. It is a deliberately transparent bounded analogue, not the paper's ERS/EKM/PP/PR average.

## Implementation

Eight public OpenML classification datasets—iris, diabetes, blood-transfusion, WDBC, credit-g, spambase, breast-w, and Australian—were capped at 1,800 rows. Each seed executed 72 actions per dataset, producing 576 real transitions. Actions crossed imputation, scaling, feature selection, model family, and complexity, with a controlled 12.5% invalid-action share.

The state constructor recorded row/feature counts, missing and categorical fractions, class count, and minority fraction. The action described imputer, scaler, selector, model family, complexity, and invalid-operation type. Real execution returned post-operation feature count, validation score/bin, runtime/bin, failure state, and error type.

The structured world model is a small ensemble of random-forest classifiers plus a score regressor over one-hot structured state/action fields. Dataset identity is excluded. The empirical control predicts modal fields and mean score for matching action signatures. The prompt-only control serializes the same state and action for Qwen2.5-Instruct and parses its JSON prediction. Four GPU workers shard LLM inference; rank 0 builds the corpus, fits predictors, and evaluates matched search.

For search, all-real execution evaluates 30 candidate workflows per held-out dataset. The hybrid batch-predicts all candidates, executes the highest-ranked safe subset, and periodically verifies predicted states through real execution. Predictor time is included in the hybrid wall clock. An early unbatched implementation was slower (0.364×); batching candidate inference was a consequential, measured implementation change, not an excluded overhead.

## Transition evidence

Across six dataset-disjoint splits (864 held-out transitions total, 144 per seed), the structured predictor led on the aggregate and score error:

| Metric (mean across seeds) | Structured | Prompt Qwen2.5-0.5B | Empirical lookup |
|---|---:|---:|---:|
| Mean field accuracy ↑ | **0.735** | 0.530 | 0.722 |
| Validation-score RMSE ↓ | **0.150** | 0.375 | — |
| Failure Brier score ↓ | **0.00047** | 0.80778 | 0.00000 |

The lookup's perfect failure Brier score reflects the deliberately repeated invalid-action signatures; it is a strong control, not a realistic universal simulator. Structured failure predictions were also well calibrated and generalized across dataset identity. Prompt Qwen's mean invalid-transition rate—predicting success for a truly failing action—was 72.8% across these six splits; structured and lookup were 0%.

The structured aggregate exceeded lookup on four of six reported splits only narrowly in the overall mean. Its weakest components were exact schema-width and validation-score-bin transfer; it was strongest on failure/error state, runtime bin under dataset shift, and numeric validation-score RMSE. A Qwen2.5-1.5B prompt control did not close the gap: two independent null-safe runs produced mean field accuracy 0.163 and score RMSE 0.510 versus structured 0.668–0.671 and 0.140. Because the larger model often returned nulls or predicted failure indiscriminately, this is best read as prompt-adherence evidence, not a general ranking of model capability.

## Routing evidence

The aggressive 15% policy was tested across four dataset-disjoint seeds:

| Seed | Held-out datasets | Speedup ↑ | Best-score retention ↑ | Real executions removed ↑ |
|---:|---|---:|---:|---:|
| 17 | australian, breast-w | 2.111× | 98.75% | 70.0% |
| 31 | WDBC, iris | 1.952× | 100.36% | 66.7% |
| 47 | iris, spambase | 2.450× | 99.88% | 65.0% |
| 73 | iris, credit-g | 2.192× | 97.79% | 65.0% |
| **Mean** | — | **2.176×** | **99.20%** | **66.7%** |

A policy sweep on seed 17 behaved monotonically: 15%, 30%, 45%, and 60% execute fractions yielded 2.111×, 1.689×, 1.312×, and 1.186× speedup. The 30–60% policies all retained at least 100% of the measured all-real best score on that split; the 15% policy traded 1.25% score for the largest speedup.

The lower acceleration than DSWorld's 3–6× is expected from the bounded substitution: real sklearn workflows took only tens of milliseconds, so fixed prediction and Python overheads occupy a much larger fraction of wall time. This setup therefore tests the causal routing effect conservatively.

## Generalization and failure boundaries

Dataset identity never entered the predictor. Two stricter experiments also removed an entire operation family from training and tested that family only on held-out datasets:

| Held-out family | Test transitions | Structured field accuracy | Prompt Qwen | Lookup | Structured score RMSE | Prompt score RMSE |
|---|---:|---:|---:|---:|---:|---:|
| SVC | 39 | **0.528** | 0.492 | 0.405 | **0.141** | 0.370 |
| Random forest | 36 | 0.511 | **0.583** | 0.367 | **0.128** | 0.371 |

Structured score and failure predictions transferred, but exact runtime/score bins did not: runtime-bin accuracy was 0.154 on unseen SVC and 0.222 on unseen random forest. The random-forest holdout also reversed the aggregate structured-versus-Qwen ordering. The claim is therefore supported for dataset shift and overall prediction, but not uniformly across unseen operation families.

## Compute and provenance

All formal evidence came from OpenResearch-supervised Kubernetes Jobs on **NVIDIA RTX PRO 6000 Blackwell** GPUs. Each run allocated four GPUs for distributed prompt inference; peak concurrency was **16 GPUs**. Actual end-to-end elapsed wall time from the first Kubernetes submission through the final terminal run was **0.837021 hours**. Successful scientific runs took about 7.5–8.6 minutes each. Failed startup/parser attempts are not counted as evidence.

Important lineage:

- [Batched router inference](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/batched-router-inference) established the reference transition and routed-search result.
- [15% routing](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-execute-15-percent) and split seeds [31](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-15-split-seed-31), [47](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-15-split-seed-47), and [73](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-15-split-seed-73) tested the speed-quality frontier and robustness.
- [SVC holdout](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/svc-operation-family-holdout) and [random-forest holdout](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/random-forest-operation-family-holdout) tested cross-family transfer.
- [Qwen2.5-1.5B null-safe control](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/robust-1-5b-json-parsing) tested a stronger prompt-only baseline.

Every branch used the identical command `bash run.sh`; variants live in committed code/config. Values in the figure, tables, and `results/summary.json` were transcribed from terminal `FINAL_RESULT_JSON` logs.

## Assessment

The reproduction supports the central mechanism: structured transition learning can outperform prompt-only prediction on public data-science states, and a cost-aware router can remove most executions while preserving the best found score. It does not reproduce the paper's scale or its full numerical speedup. A full-scale reproduction still needs the authors' transition schema and code, DSWorld-8K or an equivalent licensed agent corpus, Qwen3-8B SFT/GRPO and reflective optimization, and matched MLE-Bench agent inference/training.

The bounded verdict is therefore **partially reproduced**, with the routing direction and dataset-disjoint aggregate aligned, and operation-family generalization explicitly mixed.
