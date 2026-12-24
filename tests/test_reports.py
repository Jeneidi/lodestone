"""Reproduce the published SQuAD comparisons offline from source ranks."""

import csv
import json
import math
from pathlib import Path

import pytest
from evals.stats import bootstrap_ci

REPORTS = Path(__file__).resolve().parents[1] / "evals" / "reports"


def test_saved_retrieval_results():
    report = json.loads((REPORTS / "results.json").read_text())
    meta = report["metadata"]
    qids, docs, articles, *ranks = zip(*report["ranks"], strict=True)
    assert len(set(qids)) == len(qids) == meta["n_questions"]
    assert len(set(docs)) == len(qids) == meta["n_source_docs"] == meta["n_docs"]
    assert len(set(articles)) == meta["n_articles"] > 1
    assert meta["pipelines_requested"] == meta["pipelines_completed"]
    names = report["rank_columns"][3:]
    assert names == meta["pipelines_completed"]
    assert names[0] == meta["reference_pipeline"] == "hybrid_rrf_fixed"
    groups = [f"doc:{doc}" for doc in docs]
    reference = {}
    for name, column in zip(names, ranks, strict=True):
        pipeline = report["pipelines"][name]
        assert pipeline["n_queries"] == len(qids)
        for key, scores in _scores(column).items():
            summary = pipeline["summary"][key]
            assert bootstrap_ci(scores, groups=groups) == pytest.approx(
                (summary["mean"], summary["ci_lo"], summary["ci_hi"])
            )
            if name == names[0]:
                reference[key] = scores
            elif key != "mrr":
                paired = report["comparisons"][name][key]
                diff = [a - b for a, b in zip(reference[key], scores, strict=True)]
                assert bootstrap_ci(diff, groups=groups) == pytest.approx(
                    (paired["delta"], paired["ci_lo"], paired["ci_hi"])
                )
                assert bootstrap_ci(diff, groups=articles)[1:] == pytest.approx(
                    paired["article_ci"]
                )

    with (REPORTS / "ablation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["label"] for r in rows}) == 12
    assert [r["label"] for r in rows] == report["ablation_rank_columns"]
    assert len(report["ablation_ranks"]) == len(qids)
    for row, column in zip(rows, zip(*report["ablation_ranks"], strict=True), strict=True):
        assert int(row["n_queries"]) == int(row["n_source_docs"]) == len(qids)
        for key, scores in _scores(column).items():
            prefix = key.replace("@", "")
            assert bootstrap_ci(scores, groups=groups) == pytest.approx(
                [float(row[f"{prefix}_{suffix}"]) for suffix in ("mean", "lo", "hi")]
            )


def _scores(ranks):
    return {
        "recall@5": [int(0 < r <= 5) for r in ranks],
        "ndcg@5": [1 / math.log2(r + 1) if 0 < r <= 5 else 0 for r in ranks],
        "mrr": [1 / r if r else 0 for r in ranks],
    }
