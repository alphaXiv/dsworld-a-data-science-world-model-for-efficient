# DSWorld bounded public reproduction

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/notebooks/dsworld_reproduction.py)

Exact Molab URL: https://molab.marimo.io/github/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/notebooks/dsworld_reproduction.py

This repository tests two claims from **DSWorld: A Data Science World Model for Efficient Autonomous Agents** ([arXiv:2607.15901](https://arxiv.org/abs/2607.15901)): whether a structured transition model predicts data-science state changes more accurately than a prompt-only LLM, and whether cost-aware simulation reduces search time without materially reducing the best validation score.

**Assessment: partially reproduced.** Across six dataset-disjoint splits, structured mean field accuracy was **0.735** versus **0.530** for prompt-only Qwen2.5-0.5B (+38.8% relative) and **0.722** for empirical lookup. Aggressive routed search averaged **2.176× speedup**, **99.20% best-score retention**, and **66.7% fewer real executions** across four seeds. The paper reports a 35.6% transition-prediction gain and 3–6× inference acceleration; our metrics and scale are not numerically comparable, and operation-family transfer was mixed.

The reproduction substitutes 576 deterministic transitions from eight public OpenML datasets, compact random-forest predictors, Qwen2.5-0.5B/1.5B prompt controls, and sklearn workflow search for the paper's DSWorld-8K corpus, Qwen3-8B simulator, reflective RL loop, and MLE-Bench agents. Formal runs used Kubernetes on NVIDIA RTX PRO 6000 Blackwell GPUs, with **16 GPUs peak** and **0.837021 elapsed wall hours**.

- [Read the detailed report](reports/dsworld/report.md)
- [Read the extended implementation and field-level report](reports/dsworld-reproduction/report.md)
- [Open the self-contained marimo notebook](notebooks/dsworld_reproduction.py)
- [Inspect the measured summary data](results/summary.json)

## Experiment log

Every formal experiment inherited the exact command shown below from the frozen root. Each listed run used Kubernetes and 4× NVIDIA RTX PRO 6000 Blackwell GPUs; up to four ran concurrently.

| Branch / experiment | Purpose or change | Exact run command | Assessment / outcome | Compute |
|---|---|---|---|---|
| `main` | Public report, notebook, and stable implementation | — | Not run as an experiment (publication surface) | None |
| [Batched router inference](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/batched-router-inference) | Dataset-disjoint reference; batch predictor calls | `bash run.sh` | 1.689× speedup; 100.96% score retention | Kubernetes, 4× Blackwell |
| [Route execute 15%](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-execute-15-percent) | Aggressive cost-aware routing | `bash run.sh` | 2.111×; 98.75% retention | Kubernetes, 4× Blackwell |
| [Seed 31](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-15-split-seed-31) / [47](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-15-split-seed-47) / [73](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/route-15-split-seed-73) | Dataset-disjoint aggressive-router robustness | `bash run.sh` | 1.952–2.450×; 97.79–100.36% retention | Kubernetes, 4× each |
| [SVC family holdout](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/svc-operation-family-holdout) | Exclude SVC from training | `bash run.sh` | Structured field accuracy 0.528 vs Qwen 0.492 | Kubernetes, 4× Blackwell |
| [Random-forest family holdout](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/random-forest-operation-family-holdout) | Exclude random forest from training | `bash run.sh` | Structured 0.511 vs Qwen 0.583; score RMSE favored structured | Kubernetes, 4× Blackwell |
| [Robust Qwen2.5-1.5B control](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/tree/orx/robust-1-5b-json-parsing) | Stronger prompt-only model and null-safe parsing | `bash run.sh` | Structured 0.671 vs prompt-only 0.163 | Kubernetes, 4× Blackwell |

The initial Kubernetes children only corrected shell evaluation and Blackwell image compatibility; they produced no scientific metrics. Run evidence and raw IDs remain in the OpenResearch experiment descriptions and logs rather than this landing page.

## Reproduce

The formal command is:

```bash
bash run.sh
```

It expects four CUDA-visible GPUs and network access to public OpenML and Hugging Face assets. Hyperparameters live in `config.json`; branch variants change code/config, never the command. The script prints corpus provenance, transition metrics, routing metrics, GPU inventory, and a terminal `FINAL_RESULT_JSON` to standard output.

For the already-produced evidence, use the notebook locally with `marimo edit notebooks/dsworld_reproduction.py` or open it directly in Molab using the badge above.
