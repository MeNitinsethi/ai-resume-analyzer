"""Evaluate extraction quality and match-score separation on synthetic data.

Writes outputs/metrics.json. Metrics are honest but synthetic: they prove
the parser and rubric behave as designed, not that scores predict hiring.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from resume_analyzer import analyze, extract_skills  # noqa: E402
from synthetic import generate_dataset, make_job_description  # noqa: E402


def pairwise_auc(positive: list[float], negative: list[float]) -> float:
    wins = 0.0
    for pos in positive:
        for neg in negative:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positive) * len(negative))


def main() -> int:
    dataset = generate_dataset(per_role_strength=30, seed=42)

    tp = fp = fn = 0
    for resume in dataset:
        found = set(extract_skills(resume.text))
        tp += len(found & resume.true_skills)
        fp += len(found - resume.true_skills)
        fn += len(resume.true_skills - found)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    strong_scores: list[float] = []
    weak_scores: list[float] = []
    for resume in dataset:
        jd_text = make_job_description(resume.role, years=5)
        score = analyze(resume.text, jd_text).score
        (strong_scores if resume.strength == "strong" else weak_scores).append(score)

    # Adversarial probe: skills described in words outside the taxonomy.
    # This is where a rule-based extractor honestly fails.
    probe = [
        ("Built gradient-boosted tree ensembles for churn prediction.", {"XGBoost", "Machine Learning"}),
        ("Ran container orchestration for forty microservices.", {"Kubernetes", "Docker"}),
        ("Wrote analytical queries joining twelve warehouse tables.", {"SQL", "Data Warehousing"}),
        ("Fine-tuned transformer models for document understanding.", {"Deep Learning", "NLP"}),
        ("Automated nightly data movement between source systems and the warehouse.", {"ETL"}),
        ("Built dashboards for executives in a BI tool.", {"Power BI"}),
        ("Used Python and SQL every day.", {"Python", "SQL"}),
        ("Trained models with PyTorch on GPU clusters.", {"PyTorch", "Machine Learning"}),
    ]
    probe_tp = probe_fp = probe_fn = 0
    for text, truth in probe:
        found = set(extract_skills(text))
        probe_tp += len(found & truth)
        probe_fp += len(found - truth)
        probe_fn += len(truth - found)
    probe_precision = probe_tp / (probe_tp + probe_fp) if probe_tp + probe_fp else 0.0
    probe_recall = probe_tp / (probe_tp + probe_fn) if probe_tp + probe_fn else 0.0

    metrics = {
        "dataset": {
            "synthetic_resumes": len(dataset),
            "roles": sorted({r.role for r in dataset}),
            "seed": 42,
            "real_personal_data": False,
        },
        "skill_extraction": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "paraphrase_probe": {
            "snippets": len(probe),
            "precision": round(probe_precision, 4),
            "recall": round(probe_recall, 4),
            "note": "Skills described without taxonomy words are missed. This is the real-world failure mode.",
        },
        "match_score_separation": {
            "strong_mean_score": round(statistics.mean(strong_scores), 2),
            "weak_mean_score": round(statistics.mean(weak_scores), 2),
            "strong_min_score": min(strong_scores),
            "weak_max_score": max(weak_scores),
            "auc_strong_vs_weak": round(pairwise_auc(strong_scores, weak_scores), 4),
        },
        "honest_limits": [
            "Synthetic resumes use taxonomy vocabulary, so extraction scores are a ceiling, not field performance.",
            "Score separation is by construction (strong resumes cover more required skills); it validates the rubric, not hiring outcomes.",
            "No semantic matching: a skill described without taxonomy words will be missed.",
        ],
    }

    out = Path(__file__).resolve().parent.parent / "outputs" / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
