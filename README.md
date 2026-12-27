# AI Resume Analyzer

An explainable resume-to-job-description matcher: skill extraction, required
vs preferred gap analysis, a transparent 100-point match score, and
suggestions that never encourage inventing experience.

Pure Python standard library. No dependencies, no API keys, no real
personal data anywhere in this repository.

## What it does

1. **Skill extraction** against a curated taxonomy of 60+ skills with alias
   handling (`sklearn` -> `scikit-learn`, `k8s` -> `Kubernetes`,
   `Google Cloud` -> `GCP`) and simple negation handling
   ("no experience with Kubernetes" does not count as a skill).
2. **Job-description parsing** that separates required skills from
   preferred skills and reads the years-of-experience requirement.
3. **Match score (0-100)** with a component breakdown:
   required coverage 50, preferred coverage 15, experience fit 15,
   evidence depth 10, quantified impact 10. Components that do not apply
   to a given job description are dropped and the rest renormalised.
4. **Gap suggestions** ranked by importance: missing required skills,
   weak evidence (skill listed but never shown in experience),
   unquantified bullets, and experience gaps. Every suggestion is phrased
   as "add evidence if true, otherwise build a project first".

## Quick start

```bash
python3 src/resume_analyzer.py examples/resume.txt examples/job_description.txt
python3 src/resume_analyzer.py examples/resume.txt examples/job_description.txt --json
python3 src/evaluate.py        # regenerate outputs/metrics.json
python3 tests/test_resume_analyzer.py   # 11 tests, also pytest-compatible
```

Example output:

```text
Match score: 75.83/100
  required_coverage: 33.33
  preferred_coverage: 7.5
  experience_fit: 15.0
  evidence_depth: 10.0
  quantified_impact: 10.0
Matched required: Machine Learning, Python, SQL, scikit-learn
Missing required: Statistics, Pandas
```

## Measured results (synthetic data, seed 42)

240 synthetic resumes across 4 roles (Data Scientist, Data Engineer,
ML Engineer, Backend Engineer), generated with known skill labels.
Full numbers in `outputs/metrics.json`.

| Check | Result |
| --- | --- |
| Skill extraction precision | 1.000 |
| Skill extraction recall | 1.000 |
| Paraphrase probe recall (8 snippets) | 0.214 |
| Strong-resume mean score | 82.58 |
| Weak-resume mean score | 44.45 |
| Strong vs weak AUC | 1.000 |

## Honest limits

- **Extraction scores are a ceiling, not field performance.** Synthetic
  resumes use taxonomy vocabulary by construction. The paraphrase probe
  shows the real failure mode: describe a skill without taxonomy words
  ("container orchestration" instead of Kubernetes) and recall drops to
  0.214. There is no semantic or embedding-based matching.
- **Score separation is by construction.** Strong resumes were generated
  to cover more required skills, so AUC 1.0 validates that the rubric
  rewards coverage as designed. It says nothing about hiring outcomes.
- **Rule-based parsing is brittle.** Unusual resume layouts, scanned PDFs,
  and skills outside the taxonomy will be missed. Input is plain text;
  PDF/DOCX parsing is out of scope.
- **Negation handling is a four-word window**, not language understanding.
- This tool is for a candidate improving their own resume. It is not a
  hiring filter and should not be used to rank real applicants.

## Design choices

- Deterministic and dependency-free so every point of the score can be
  traced to a line of text.
- Ambiguous aliases are excluded on purpose: bare `js` was removed after
  evaluation showed it matching inside `Node.js` (7 false positives).
- Suggestions are written to protect the candidate: claim only what is
  true, show evidence, quantify results.

## Layout

```text
src/resume_analyzer.py   taxonomy, extraction, JD parsing, scoring, CLI
src/synthetic.py         deterministic synthetic resumes and JDs
src/evaluate.py          metrics generation
tests/                   11 tests
examples/                sample resume and job description (fictional)
outputs/metrics.json     measured results
```
