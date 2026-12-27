import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from resume_analyzer import (  # noqa: E402
    analyze,
    count_quantified_bullets,
    estimate_experience_years,
    extract_skills,
    parse_job_description,
)
from synthetic import generate_dataset, make_job_description  # noqa: E402

JD = """Data Scientist

We need 5+ years of experience.

Required skills:
- Python
- SQL
- Machine Learning
- scikit-learn

Preferred skills:
- PyTorch
- Power BI
"""

STRONG_RESUME = """Candidate Example
Summary
Data Scientist with 8 years of experience.

Skills
Python, SQL, Machine Learning, sklearn, PyTorch

Experience
Senior Data Scientist, Fictional Company, 2018 - present
- Built Python models with scikit-learn that lifted conversion by 18%.
- Wrote SQL pipelines processing 250k records daily.
- Led machine learning delivery that cut reporting time by 4 hours.
"""

WEAK_RESUME = """Candidate Example
Summary
Analyst with 2 years of experience.

Skills
Excel, Tableau

Experience
Analyst, Fictional Company, 2024 - present
- Prepared weekly reports.
"""


def test_alias_extraction():
    found = extract_skills("I use sklearn, k8s and Google Cloud daily.")
    assert "scikit-learn" in found
    assert "Kubernetes" in found
    assert "GCP" in found


def test_negation_not_extracted():
    found = extract_skills("Strong Python. No experience with Kubernetes yet.")
    assert "Python" in found
    assert "Kubernetes" not in found


def test_positive_after_negation_counts():
    text = "No experience with Docker in my first role. Later I shipped Docker services."
    assert "Docker" in extract_skills(text)


def test_jd_required_vs_preferred():
    jd = parse_job_description(JD)
    assert set(jd.required_skills) == {"Python", "SQL", "Machine Learning", "scikit-learn"}
    assert set(jd.preferred_skills) == {"PyTorch", "Power BI"}
    assert jd.years_required == 5


def test_experience_years_explicit_and_ranges():
    assert estimate_experience_years("Engineer with 9 years of experience.") == 9
    assert estimate_experience_years("Role A 2018 - 2021\nRole B 2021 - present", 2026) == 8
    assert estimate_experience_years("No dates here.") is None


def test_quantified_bullets():
    assert count_quantified_bullets(STRONG_RESUME) == 3
    assert count_quantified_bullets(WEAK_RESUME) == 0


def test_strong_beats_weak_and_breakdown_sums():
    strong = analyze(STRONG_RESUME, JD)
    weak = analyze(WEAK_RESUME, JD)
    assert strong.score > weak.score
    assert strong.score >= 85
    assert weak.score <= 25
    assert abs(sum(strong.breakdown.values()) - strong.score) < 0.05
    assert strong.missing_required == []
    assert set(weak.missing_required) == {"Python", "SQL", "Machine Learning", "scikit-learn"}


def test_gap_suggestions_never_encourage_lying():
    result = analyze(WEAK_RESUME, JD)
    joined = " ".join(result.suggestions).lower()
    assert "missing required skill: python" in joined
    assert "genuinely" in joined
    assert "before claiming it" in joined


def test_score_monotonic_when_adding_required_skill():
    base = analyze(WEAK_RESUME, JD).score
    improved_text = WEAK_RESUME.replace("Excel, Tableau", "Excel, Tableau, Python, SQL")
    assert analyze(improved_text, JD).score > base


def test_synthetic_extraction_quality():
    dataset = generate_dataset(per_role_strength=10, seed=7)
    tp = fp = fn = 0
    for resume in dataset:
        found = set(extract_skills(resume.text))
        tp += len(found & resume.true_skills)
        fp += len(found - resume.true_skills)
        fn += len(resume.true_skills - found)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    assert precision >= 0.95
    assert recall >= 0.95


def test_synthetic_strong_scores_above_weak():
    dataset = generate_dataset(per_role_strength=10, seed=7)
    strong = [analyze(r.text, make_job_description(r.role)).score
              for r in dataset if r.strength == "strong"]
    weak = [analyze(r.text, make_job_description(r.role)).score
            for r in dataset if r.strength == "weak"]
    assert min(strong) > max(weak)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} tests passed")
