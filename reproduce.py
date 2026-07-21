#!/usr/bin/env python3
"""Bounded, dataset-disjoint reproduction of the DSWorld transition claims."""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
TMP = Path("/tmp/dsworld_reproduction")

OPENML_DATASETS = [
    (61, "iris"),
    (37, "diabetes"),
    (1464, "blood-transfusion"),
    (1510, "wdbc"),
    (31, "credit-g"),
    (44, "spambase"),
    (15, "breast-w"),
    (40981, "australian"),
]


def init_dist():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    return rank, dist.get_world_size(), local_rank


def print_flush(*args):
    print(*args, flush=True)


def load_config():
    return json.loads((ROOT / "config.json").read_text())


def gpu_inventory():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip().splitlines()
    except Exception as exc:
        return [f"unavailable: {exc}"]


def fetch_datasets(cfg):
    datasets = []
    failures = []
    for data_id, expected_name in OPENML_DATASETS:
        try:
            bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
            X = bunch.data.copy()
            y = pd.Series(bunch.target).copy()
            valid = y.notna()
            X, y = X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)
            if len(X) > cfg["max_rows"]:
                idx = np.random.default_rng(cfg["seed"] + data_id).choice(
                    len(X), cfg["max_rows"], replace=False
                )
                X, y = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
            if X.shape[1] > 80:
                X = X.iloc[:, :80]
            le = LabelEncoder()
            y_enc = le.fit_transform(y.astype(str))
            if len(np.unique(y_enc)) < 2 or len(np.unique(y_enc)) > 20:
                raise ValueError(f"unsupported class count {len(np.unique(y_enc))}")
            datasets.append((str(data_id), expected_name, X, y_enc))
            print_flush(f"DATASET_OK id={data_id} name={expected_name} rows={len(X)} cols={X.shape[1]}")
        except Exception as exc:
            failures.append({"id": data_id, "name": expected_name, "error": str(exc)[:180]})
            print_flush(f"DATASET_SKIP id={data_id} name={expected_name} error={str(exc)[:180]}")
    if len(datasets) < 5:
        raise RuntimeError(f"Only {len(datasets)} OpenML datasets loaded; need at least five")
    return datasets, failures


def dataset_state(dataset_id, name, X, y):
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    counts = np.bincount(y)
    return {
        "dataset_id": dataset_id,
        "dataset_name": name,
        "rows": int(len(X)),
        "features_before": int(X.shape[1]),
        "missing_fraction": float(X.isna().mean().mean()),
        "categorical_fraction": float(len(cat_cols) / max(X.shape[1], 1)),
        "classes": int(len(counts)),
        "minority_fraction": float(counts.min() / counts.sum()),
    }


def action_space(seed, count):
    actions = []
    for imputer in ["median", "most_frequent"]:
        for scale in ["none", "standard", "minmax"]:
            for selector in ["all", "half"]:
                for model in ["logreg", "rf", "extra", "svc"]:
                    for complexity in ["small", "large"]:
                        actions.append(
                            {
                                "imputer": imputer,
                                "scale": scale,
                                "selector": selector,
                                "model": model,
                                "complexity": complexity,
                                "invalid": "none",
                            }
                        )
    invalid = []
    for failure in ["bad_parameter", "missing_column", "impossible_selector"]:
        for model in ["logreg", "rf", "svc"]:
            invalid.append(
                {
                    "imputer": "median",
                    "scale": "standard",
                    "selector": "all",
                    "model": model,
                    "complexity": "small",
                    "invalid": failure,
                }
            )
    rng = random.Random(seed)
    rng.shuffle(actions)
    good_n = max(1, count - max(6, count // 8))
    selected = actions[:good_n]
    while len(selected) < count:
        selected.append(dict(invalid[(len(selected) - good_n) % len(invalid)]))
    rng.shuffle(selected)
    for i, action in enumerate(selected):
        action["action_id"] = i
    return selected


def make_pipeline(X, action, seed):
    if action["invalid"] == "bad_parameter":
        raise ValueError("C must be strictly positive")
    if action["invalid"] == "missing_column":
        raise KeyError("requested column does not exist")
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_steps = [("impute", SimpleImputer(strategy=action["imputer"]))]
    if action["scale"] == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif action["scale"] == "minmax":
        num_steps.append(("scale", MinMaxScaler()))
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False, max_categories=20
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )
    pre = ColumnTransformer(transformers, sparse_threshold=0)
    if action["model"] == "logreg":
        model = LogisticRegression(
            C=0.2 if action["complexity"] == "small" else 2.0,
            max_iter=250,
            random_state=seed,
        )
    elif action["model"] == "rf":
        model = RandomForestClassifier(
            n_estimators=24 if action["complexity"] == "small" else 72,
            max_depth=5 if action["complexity"] == "small" else None,
            n_jobs=2,
            random_state=seed,
        )
    elif action["model"] == "extra":
        model = ExtraTreesClassifier(
            n_estimators=24 if action["complexity"] == "small" else 72,
            max_depth=6 if action["complexity"] == "small" else None,
            n_jobs=2,
            random_state=seed,
        )
    else:
        model = SVC(C=0.5 if action["complexity"] == "small" else 4.0, gamma="scale")
    steps = [("preprocess", pre)]
    if action["invalid"] == "impossible_selector":
        steps.append(("select", SelectPercentile(f_classif, percentile=0)))
    elif action["selector"] == "half":
        steps.append(("select", SelectPercentile(f_classif, percentile=50)))
    steps.append(("model", model))
    return Pipeline(steps)


def execute_transition(ds, action, seed):
    dataset_id, name, X, y = ds
    state = dataset_state(dataset_id, name, X, y)
    start = time.perf_counter()
    result = {
        **state,
        **action,
        "failure": 0,
        "error_type": "none",
        "validation_score": 0.0,
        "features_after": state["features_before"],
    }
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=seed, stratify=y
        )
        pipe = make_pipeline(X_train, action, seed)
        pipe.fit(X_train, y_train)
        result["validation_score"] = float(pipe.score(X_test, y_test))
        transformed = pipe.named_steps["preprocess"].transform(X_train.iloc[:5])
        n_after = int(transformed.shape[1])
        if "select" in pipe.named_steps:
            n_after = int(pipe.named_steps["select"].transform(transformed).shape[1])
        result["features_after"] = n_after
    except Exception as exc:
        result["failure"] = 1
        msg = str(exc).lower()
        if "column" in msg or isinstance(exc, KeyError):
            error_type = "missing_column"
        elif "feature" in msg or "percentile" in msg or "0 sample" in msg:
            error_type = "selector_error"
        else:
            error_type = "parameter_error"
        result["error_type"] = error_type
    result["runtime_seconds"] = float(time.perf_counter() - start)
    return result


def build_corpus(datasets, cfg):
    rows = []
    for d_idx, ds in enumerate(datasets):
        actions = action_space(cfg["seed"] + d_idx * 101, cfg["actions_per_dataset"])
        for j, action in enumerate(actions):
            row = execute_transition(ds, action, cfg["seed"] + j)
            rows.append(row)
        print_flush(f"CORPUS_PROGRESS dataset={ds[1]} transitions={len(actions)}")
    df = pd.DataFrame(rows)
    good_runtime = df.loc[df.failure == 0, "runtime_seconds"]
    q1, q2 = good_runtime.quantile([0.40, 0.75]).tolist()
    df["runtime_bin"] = np.where(
        df.failure == 1,
        "failed",
        np.where(df.runtime_seconds <= q1, "fast", np.where(df.runtime_seconds <= q2, "medium", "slow")),
    )
    df["score_bin"] = np.where(
        df.failure == 1,
        "failed",
        np.where(df.validation_score < 0.65, "low", np.where(df.validation_score < 0.82, "medium", "high")),
    )
    return df, {"runtime_q40": q1, "runtime_q75": q2}


def feature_columns(cfg):
    numeric = [
        "rows",
        "features_before",
        "missing_fraction",
        "categorical_fraction",
        "classes",
        "minority_fraction",
    ]
    categorical = ["imputer", "scale", "selector", "model", "complexity", "invalid"]
    if cfg.get("include_dataset_identity"):
        categorical.append("dataset_name")
    return numeric, categorical


def model_matrix(train, test, cfg):
    numeric, categorical = feature_columns(cfg)
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        sparse_threshold=0,
    )
    X_train = pre.fit_transform(train)
    X_test = pre.transform(test)
    return X_train, X_test, pre


def safe_ece(y, p, bins=8):
    y = np.asarray(y)
    p = np.asarray(p)
    total = len(y)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def evaluate_predictions(test, pred, failure_prob, name):
    fields = ["failure", "error_type", "features_after", "score_bin", "runtime_bin"]
    metrics = {f"{field}_accuracy": float(accuracy_score(test[field], pred[field])) for field in fields}
    metrics["field_accuracy_mean"] = float(np.mean([metrics[f"{f}_accuracy"] for f in fields]))
    metrics["score_rmse"] = float(mean_squared_error(test.validation_score, pred.validation_score) ** 0.5)
    metrics["score_1_minus_rmse"] = 1.0 - metrics["score_rmse"]
    metrics["failure_brier"] = float(brier_score_loss(test.failure, failure_prob))
    metrics["failure_ece"] = safe_ece(test.failure.to_numpy(), np.asarray(failure_prob))
    failed = test.failure.to_numpy() == 1
    metrics["invalid_transition_rate"] = float(
        np.mean(np.asarray(pred.failure)[failed] == 0) if failed.any() else 0.0
    )
    metrics["method"] = name
    return metrics


def structured_and_lookup(train, test, cfg):
    X_train, X_test, pre = model_matrix(train, test, cfg)
    labels = ["failure", "error_type", "features_after", "score_bin", "runtime_bin"]
    pred = pd.DataFrame(index=test.index)
    models = {}
    failure_prob = np.zeros(len(test))
    for label in labels:
        clf = RandomForestClassifier(
            n_estimators=240, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=4,
            random_state=cfg["seed"] + len(label)
        )
        clf.fit(X_train, train[label])
        pred[label] = clf.predict(X_test)
        models[label] = clf
        if label == "failure":
            classes = list(clf.classes_)
            failure_prob = clf.predict_proba(X_test)[:, classes.index(1)] if 1 in classes else np.zeros(len(test))
    reg = RandomForestRegressor(
        n_estimators=240, min_samples_leaf=2, n_jobs=4, random_state=cfg["seed"] + 91
    )
    reg.fit(X_train, train.validation_score)
    pred["validation_score"] = np.clip(reg.predict(X_test), 0, 1)
    models["score_regressor"] = reg
    structured_metrics = evaluate_predictions(test, pred, failure_prob, "structured")

    keys = ["model", "scale", "selector", "complexity", "invalid"]
    lookup = {}
    for key, group in train.groupby(keys, dropna=False):
        lookup[key] = {
            label: group[label].mode().iloc[0] for label in labels
        }
        lookup[key]["validation_score"] = float(group.validation_score.mean())
        lookup[key]["failure_prob"] = float(group.failure.mean())
    global_default = {label: train[label].mode().iloc[0] for label in labels}
    global_default["validation_score"] = float(train.validation_score.mean())
    global_default["failure_prob"] = float(train.failure.mean())
    lookup_rows = []
    lookup_probs = []
    for _, row in test.iterrows():
        key = tuple(row[k] for k in keys)
        value = lookup.get(key, global_default)
        lookup_rows.append(value)
        lookup_probs.append(value["failure_prob"])
    lookup_pred = pd.DataFrame(lookup_rows, index=test.index)
    lookup_metrics = evaluate_predictions(test, lookup_pred, lookup_probs, "empirical_lookup")
    return structured_metrics, lookup_metrics, pred, models, pre


def llm_prompt(row):
    state = {
        "rows": row["rows"],
        "features": row["features_before"],
        "missing_fraction": round(row["missing_fraction"], 3),
        "categorical_fraction": round(row["categorical_fraction"], 3),
        "classes": row["classes"],
        "minority_fraction": round(row["minority_fraction"], 3),
    }
    action = {k: row[k] for k in ["imputer", "scale", "selector", "model", "complexity", "invalid"]}
    return (
        "Predict the result of this tabular ML operation without executing it. "
        "Return only JSON with keys failure (0 or 1), error_type (none, missing_column, selector_error, parameter_error), "
        "features_after (integer), score_bin (failed, low, medium, high), runtime_bin (failed, fast, medium, slow), "
        "validation_score (0 to 1), and failure_probability (0 to 1).\n"
        f"state={json.dumps(state)}\naction={json.dumps(action)}"
    )


def parse_llm(text, row):
    match = re.search(r"\{.*\}", text, flags=re.S)
    try:
        value = json.loads(match.group(0)) if match else {}
    except Exception:
        value = {}
    valid_error = {"none", "missing_column", "selector_error", "parameter_error"}
    valid_score = {"failed", "low", "medium", "high"}
    valid_runtime = {"failed", "fast", "medium", "slow"}
    try:
        failure = int(value.get("failure", 0))
        failure = 1 if failure else 0
    except Exception:
        failure = 0
    try:
        features_after = int(value.get("features_after", row["features_before"]))
    except (TypeError, ValueError):
        features_after = int(row["features_before"])

    def clipped_number(key, default):
        try:
            number = float(value.get(key, default))
            return float(np.clip(number, 0, 1)) if np.isfinite(number) else float(default)
        except (TypeError, ValueError):
            return float(default)

    return {
        "failure": failure,
        "error_type": value.get("error_type") if value.get("error_type") in valid_error else "none",
        "features_after": features_after,
        "score_bin": value.get("score_bin") if value.get("score_bin") in valid_score else "medium",
        "runtime_bin": value.get("runtime_bin") if value.get("runtime_bin") in valid_runtime else "medium",
        "validation_score": clipped_number("validation_score", 0.5),
        "failure_probability": clipped_number("failure_probability", failure),
        "raw": text[-500:],
    }


def run_llm_shard(rows, cfg, rank, world, local_rank):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir_file = TMP / "model_dir.txt"
    if rank == 0:
        model_dir = snapshot_download(cfg["prompt_model"])
        model_dir_file.write_text(model_dir)
    dist.barrier()
    model_dir = model_dir_file.read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(f"cuda:{local_rank}")
    model.eval()
    outputs = []
    indices = list(range(rank, len(rows), world))
    for pos, idx in enumerate(indices):
        row = rows[idx]
        messages = [
            {"role": "system", "content": "You are a concise machine-learning execution predictor."},
            {"role": "user", "content": llm_prompt(row)},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(f"cuda:{local_rank}")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        decoded = tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        outputs.append({"index": idx, **parse_llm(decoded, row)})
        if (pos + 1) % 5 == 0:
            print_flush(f"LLM_PROGRESS rank={rank} completed={pos + 1}/{len(indices)}")
    (TMP / f"llm_rank_{rank}.json").write_text(json.dumps(outputs))
    dist.barrier()


def predict_candidates(rows, models, pre, cfg):
    """Predict a candidate set in one vectorized forest call."""
    frame = pd.DataFrame(rows)
    numeric, categorical = feature_columns(cfg)
    X = pre.transform(frame[numeric + categorical])
    failure_model = models["failure"]
    classes = list(failure_model.classes_)
    if 1 in classes:
        failure_probabilities = failure_model.predict_proba(X)[:, classes.index(1)]
    else:
        failure_probabilities = np.zeros(len(rows))
    scores = np.clip(models["score_regressor"].predict(X), 0, 1)
    runtime_bins = models["runtime_bin"].predict(X)
    return [
        {
            "score": float(scores[i]),
            "failure_probability": float(failure_probabilities[i]),
            "runtime_bin": str(runtime_bins[i]),
        }
        for i in range(len(rows))
    ]


def run_search(datasets_by_name, test_names, models, pre, cfg):
    per_dataset = []
    for ds_name in test_names:
        ds = datasets_by_name[ds_name]
        state = dataset_state(*ds)
        actions = action_space(cfg["seed"] + 700 + len(per_dataset), cfg["search_candidates"])

        all_start = time.perf_counter()
        all_results = [execute_transition(ds, a, cfg["seed"] + 900 + i) for i, a in enumerate(actions)]
        all_elapsed = time.perf_counter() - all_start
        all_valid = [r["validation_score"] for r in all_results if not r["failure"]]

        sim_start = time.perf_counter()
        candidate_rows = [{**state, **action} for action in actions]
        candidate_predictions = predict_candidates(candidate_rows, models, pre, cfg)
        candidates = [
            (i, action, candidate_predictions[i]) for i, action in enumerate(actions)
        ]
        safe = [c for c in candidates if c[2]["failure_probability"] < 0.5]
        safe.sort(key=lambda c: c[2]["score"], reverse=True)
        execute_n = max(2, math.ceil(len(actions) * cfg["routing_execute_fraction"]))
        selected = {c[0] for c in safe[:execute_n]}
        selected.update(range(0, len(actions), max(1, cfg["routing_period"])))
        hybrid_results = [
            execute_transition(ds, actions[i], cfg["seed"] + 1200 + i) for i in sorted(selected)
        ]
        hybrid_elapsed = time.perf_counter() - sim_start
        hybrid_valid = [r["validation_score"] for r in hybrid_results if not r["failure"]]
        best_real = max(all_valid) if all_valid else 0.0
        best_hybrid = max(hybrid_valid) if hybrid_valid else 0.0
        per_dataset.append(
            {
                "dataset": ds_name,
                "all_real_elapsed_seconds": all_elapsed,
                "hybrid_elapsed_seconds": hybrid_elapsed,
                "speedup": all_elapsed / max(hybrid_elapsed, 1e-9),
                "all_real_best_score": best_real,
                "hybrid_best_score": best_hybrid,
                "score_retention": best_hybrid / max(best_real, 1e-9),
                "all_real_executions": len(actions),
                "hybrid_real_executions": len(selected),
                "hybrid_simulations": len(actions) - len(selected),
            }
        )
    return {
        "per_dataset": per_dataset,
        "aggregate": {
            "all_real_elapsed_seconds": float(sum(r["all_real_elapsed_seconds"] for r in per_dataset)),
            "hybrid_elapsed_seconds": float(sum(r["hybrid_elapsed_seconds"] for r in per_dataset)),
            "speedup": float(sum(r["all_real_elapsed_seconds"] for r in per_dataset) / max(sum(r["hybrid_elapsed_seconds"] for r in per_dataset), 1e-9)),
            "all_real_best_score_mean": float(np.mean([r["all_real_best_score"] for r in per_dataset])),
            "hybrid_best_score_mean": float(np.mean([r["hybrid_best_score"] for r in per_dataset])),
            "score_retention": float(np.mean([r["score_retention"] for r in per_dataset])),
            "real_execution_reduction": float(1 - sum(r["hybrid_real_executions"] for r in per_dataset) / sum(r["all_real_executions"] for r in per_dataset)),
        },
    }


def main():
    started = time.time()
    rank, world, local_rank = init_dist()
    cfg = load_config()
    TMP.mkdir(parents=True, exist_ok=True)
    corpus_path = TMP / "corpus.pkl"
    meta_path = TMP / "meta.json"
    eval_path = TMP / "eval_rows.json"
    if rank == 0:
        print_flush("DSWORLD_REPRODUCTION_START")
        print_flush("CONFIG_JSON=" + json.dumps(cfg, sort_keys=True))
        print_flush("GPU_INVENTORY_JSON=" + json.dumps(gpu_inventory()))
        datasets, fetch_failures = fetch_datasets(cfg)
        corpus, runtime_thresholds = build_corpus(datasets, cfg)
        corpus.to_pickle(corpus_path)
        names = [d[1] for d in datasets]
        rng = random.Random(cfg["seed"])
        shuffled = names[:]
        rng.shuffle(shuffled)
        test_names = shuffled[-cfg["test_dataset_count"]:]
        holdout_family = cfg.get("holdout_model_family")
        if holdout_family:
            train = corpus[
                (~corpus.dataset_name.isin(test_names))
                & (corpus.model != holdout_family)
            ].reset_index(drop=True)
            test = corpus[
                corpus.dataset_name.isin(test_names)
                & (corpus.model == holdout_family)
            ].reset_index(drop=True)
        else:
            train = corpus[~corpus.dataset_name.isin(test_names)].reset_index(drop=True)
            test = corpus[corpus.dataset_name.isin(test_names)].reset_index(drop=True)
        structured, lookup, structured_pred, models, pre = structured_and_lookup(train, test, cfg)
        llm_eval = test.sample(min(cfg["llm_eval_examples"], len(test)), random_state=cfg["seed"]).reset_index(drop=True)
        eval_path.write_text(llm_eval.to_json(orient="records"))
        import pickle
        with (TMP / "models.pkl").open("wb") as handle:
            pickle.dump((models, pre), handle)
        meta = {
            "config": cfg,
            "dataset_names": names,
            "train_dataset_names": [n for n in names if n not in test_names],
            "test_dataset_names": test_names,
            "holdout_model_family": holdout_family,
            "fetch_failures": fetch_failures,
            "transition_count": len(corpus),
            "train_transition_count": len(train),
            "test_transition_count": len(test),
            "failure_prevalence": float(corpus.failure.mean()),
            "runtime_thresholds": runtime_thresholds,
            "structured": structured,
            "empirical_lookup": lookup,
        }
        meta_path.write_text(json.dumps(meta))
        print_flush("CORPUS_SUMMARY_JSON=" + json.dumps({k: meta[k] for k in ["dataset_names", "train_dataset_names", "test_dataset_names", "transition_count", "train_transition_count", "test_transition_count", "failure_prevalence", "runtime_thresholds", "fetch_failures"]}, sort_keys=True))
    dist.barrier()
    llm_rows = json.loads(eval_path.read_text())
    run_llm_shard(llm_rows, cfg, rank, world, local_rank)
    if rank == 0:
        outputs = []
        for r in range(world):
            outputs.extend(json.loads((TMP / f"llm_rank_{r}.json").read_text()))
        outputs.sort(key=lambda item: item["index"])
        llm_pred = pd.DataFrame(outputs)
        llm_test = pd.DataFrame(llm_rows)
        llm_metrics = evaluate_predictions(
            llm_test,
            llm_pred,
            llm_pred.failure_probability.to_numpy(),
            "prompt_only_" + cfg["prompt_model"].split("/")[-1].lower(),
        )
        meta = json.loads(meta_path.read_text())
        import pickle
        with (TMP / "models.pkl").open("rb") as handle:
            models, pre = pickle.load(handle)
        datasets, _ = fetch_datasets(cfg)
        datasets_by_name = {d[1]: d for d in datasets}
        search = run_search(datasets_by_name, meta["test_dataset_names"], models, pre, cfg)
        result = {
            **meta,
            "prompt_only_llm": llm_metrics,
            "search": search,
            "run": {
                "backend": "kubernetes",
                "gpu_model": "NVIDIA RTX PRO 6000 Blackwell",
                "allocated_gpu_count": world,
                "elapsed_seconds": time.time() - started,
            },
        }
        print_flush("TRANSITION_METRICS_JSON=" + json.dumps({"structured": result["structured"], "empirical_lookup": result["empirical_lookup"], "prompt_only_llm": result["prompt_only_llm"]}, sort_keys=True))
        print_flush("SEARCH_METRICS_JSON=" + json.dumps(result["search"], sort_keys=True))
        print_flush("FINAL_RESULT_JSON=" + json.dumps(result, sort_keys=True))
        print_flush("DSWORLD_REPRODUCTION_DONE")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
