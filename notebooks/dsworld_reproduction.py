import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # DSWorld, reproduced at public tabular scale

    [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/notebooks/dsworld_reproduction.py)

    **Question.** Can a structured model predict data-science state transitions well enough to replace selected real executions during search?

    This notebook opens with the already-produced Kubernetes evidence. It does not require the OpenML corpus, model checkpoints, or repository-relative files, and it does not ask you to rerun the expensive experiment.
    """)
    return


@app.cell
def _():
    transition_rows = [
        {"seed": 17, "held out": "australian + breast-w", "structured": 0.671, "prompt Qwen": 0.553, "lookup": 0.690},
        {"seed": 29, "held out": "blood-transfusion + diabetes", "structured": 0.717, "prompt Qwen": 0.398, "lookup": 0.678},
        {"seed": 41, "held out": "blood-transfusion + breast-w", "structured": 0.801, "prompt Qwen": 0.453, "lookup": 0.760},
        {"seed": 31, "held out": "wdbc + iris", "structured": 0.810, "prompt Qwen": 0.618, "lookup": 0.743},
        {"seed": 47, "held out": "iris + spambase", "structured": 0.762, "prompt Qwen": 0.613, "lookup": 0.735},
        {"seed": 73, "held out": "iris + credit-g", "structured": 0.651, "prompt Qwen": 0.548, "lookup": 0.729},
    ]
    routing_rows = [
        {"seed": 17, "speedup": 2.111, "score retained": "98.75%", "real executions removed": "70.0%"},
        {"seed": 31, "speedup": 1.952, "score retained": "100.36%", "real executions removed": "66.7%"},
        {"seed": 47, "speedup": 2.450, "score retained": "99.88%", "real executions removed": "65.0%"},
        {"seed": 73, "speedup": 2.192, "score retained": "97.79%", "real executions removed": "65.0%"},
    ]
    return routing_rows, transition_rows


@app.cell
def _(mo):
    mo.md(r"""
    ## Result in one minute

    Across six dataset-disjoint splits, the structured predictor's mean field accuracy was **0.735**, versus **0.530** for prompt-only Qwen2.5-0.5B and **0.722** for empirical lookup. Its validation-score RMSE was **0.150**, versus **0.375** for Qwen.

    The aggressive router averaged **2.176× speedup**, retained **99.20%** of the all-real best validation score, and removed **66.7%** of real executions. The direction matches DSWorld, but the paper's 3–6× inference acceleration was not reached on these millisecond-scale classical workflows.

    **Assessment: partially reproduced.** The structured model wins overall and routing improves cost-quality tradeoffs, but schema/runtime transfer is mixed and a lookup control remains highly competitive.
    """)
    return


@app.cell
def _(mo, transition_rows):
    mo.vstack([
        mo.md("## Dataset-disjoint transition evidence"),
        mo.ui.table(transition_rows, pagination=False),
        mo.md("Each row holds out both named datasets. Dataset identity is not a predictor feature."),
    ])
    return


@app.cell
def _(mo, routing_rows):
    selected_seed = mo.ui.dropdown(
        options={f"Seed {row['seed']}": index for index, row in enumerate(routing_rows)},
        value="Seed 17",
        label="Inspect a routing seed",
    )
    selected_seed
    return (selected_seed,)


@app.cell
def _(mo, routing_rows, selected_seed):
    row = routing_rows[selected_seed.value]
    mo.md(
        f"""
        ## Matched routed search: seed {row['seed']}

        The all-real and hybrid searches evaluated the same 30 candidates per held-out dataset. The hybrid batch-predicted all candidates, executed the highest-ranked subset, and periodically verified simulations with real execution.

        - **Speedup:** {row['speedup']:.3f}×
        - **Best-score retention:** {row['score retained']}
        - **Real executions removed:** {row['real executions removed']}
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What was actually implemented

    Eight public OpenML classification datasets produced 576 deterministic transitions. Each transition combined imputation, scaling, feature selection, and a small sklearn model, plus controlled invalid operations. The next state recorded schema width, validation score/bin, runtime bin, failure state, and error type.

    A compact random-forest ensemble consumed only structured dataset/action fields. Prompt-only Qwen saw the same state/action serialized as text. Empirical lookup predicted the modal/mean result for matching action signatures. Searches compared executing every workflow with cost-aware routing plus periodic real verification.

    Two operation-family holdouts exposed the boundary: structured overall field accuracy beat Qwen on unseen SVC (0.528 vs 0.492) but trailed on unseen random forest (0.511 vs 0.583), while retaining much lower score RMSE on both.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Evidence boundary

    This is not a numerical rerun of the authors' 8K agent corpus, Qwen3-8B simulator, reflective RL loop, or MLE-Bench agents. It is a public, bounded analogue designed to isolate the same two causal claims. All formal measurements came from supervised Kubernetes runs on NVIDIA RTX PRO 6000 Blackwell GPUs (16 GPUs peak, 0.837021 elapsed wall hours).

    See the [full report](https://github.com/alphaXiv/dsworld-a-data-science-world-model-for-efficient/blob/main/reports/dsworld/report.md) for branch provenance, per-claim assessments, and limitations.
    """)
    return


if __name__ == "__main__":
    app.run()
