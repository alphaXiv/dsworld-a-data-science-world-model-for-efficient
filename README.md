# DSWorld bounded reproduction

This public repository contains a bounded, dataset-disjoint reproduction of the
transition-prediction and cost-aware routing claims in **DSWorld: A Data Science
World Model for Efficient Autonomous Agents** (arXiv:2607.15901). Formal results,
the tutorial notebook, and complete provenance will be added after the supervised
Kubernetes experiments finish.

The reproduction executes deterministic tabular workflows on public OpenML
datasets, trains a compact structured transition predictor, compares it with an
empirical lookup and a prompt-only open Qwen model, and measures matched all-real
versus routed workflow search.
