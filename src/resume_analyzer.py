"""AI Resume Analyzer.

Explainable resume-to-job-description matching with no external dependencies.

The analyzer does three things:
1. Skill extraction against a curated taxonomy, with alias handling
   (for example "sklearn" -> "scikit-learn") and simple negation handling
   (for example "no experience with Kubernetes" does not count).
2. Job-description parsing that separates required skills from preferred
   skills and reads the years-of-experience requirement.
3. A transparent 100-point match score with a component breakdown and
   gap suggestions that never encourage inventing experience.

Everything here is deterministic and rule-based. That is a deliberate
choice: a hiring-adjacent score should be explainable line by line.
The honest limits of that choice are documented in the README.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Skill taxonomy: canonical name -> (category, [aliases])
# ---------------------------------------------------------------------------

TAXONOMY: dict[str, tuple[str, list[str]]] = {
    # Languages
    "Python": ("language", ["python"]),
    "SQL": ("language", ["sql"]),
    "Java": ("language", ["java"]),
    "JavaScript": ("language", ["javascript"]),  # bare "js" is too ambiguous (Node.js)
    "TypeScript": ("language", ["typescript"]),
    "Go": ("language", ["golang", "go"]),
    "Rust": ("language", ["rust"]),
    "C++": ("language", ["c++"]),
    "C#": ("language", ["c#", "c sharp"]),
    "R": ("language", ["r programming", "r language"]),
    "Scala": ("language", ["scala"]),
    # Machine learning / AI
    "Machine Learning": ("ml", ["machine learning", "ml models", "ml model"]),
    "Deep Learning": ("ml", ["deep learning"]),
    "PyTorch": ("ml", ["pytorch"]),
    "TensorFlow": ("ml", ["tensorflow"]),
    "scikit-learn": ("ml", ["scikit-learn", "sklearn", "scikit learn"]),
    "XGBoost": ("ml", ["xgboost"]),
    "NLP": ("ml", ["nlp", "natural language processing"]),
    "Computer Vision": ("ml", ["computer vision", "image classification"]),
    "LLM": ("ml", ["llm", "llms", "large language model", "large language models"]),
    "RAG": ("ml", ["rag", "retrieval augmented generation", "retrieval-augmented generation"]),
    "LangChain": ("ml", ["langchain"]),
    "LangGraph": ("ml", ["langgraph"]),
    "Prompt Engineering": ("ml", ["prompt engineering"]),
    "MLOps": ("ml", ["mlops"]),
    "Model Evaluation": ("ml", ["model evaluation", "model benchmarking"]),
    "Statistics": ("ml", ["statistics", "statistical analysis", "hypothesis testing"]),
    # Data engineering / analytics
    "Pandas": ("data", ["pandas"]),
    "NumPy": ("data", ["numpy"]),
    "Spark": ("data", ["spark", "pyspark", "apache spark"]),
    "Kafka": ("data", ["kafka", "apache kafka"]),
    "Airflow": ("data", ["airflow", "apache airflow"]),
    "dbt": ("data", ["dbt"]),
    "ETL": ("data", ["etl", "elt", "data pipelines", "data pipeline"]),
    "Data Warehousing": ("data", ["data warehouse", "data warehousing", "data mart"]),
    "Snowflake": ("data", ["snowflake"]),
    "BigQuery": ("data", ["bigquery"]),
    "Dataflow": ("data", ["dataflow"]),
    "Power BI": ("data", ["power bi", "powerbi"]),
    "Tableau": ("data", ["tableau"]),
    "Excel": ("data", ["excel", "microsoft excel"]),
    "DAX": ("data", ["dax"]),
    # Cloud / platform
    "AWS": ("cloud", ["aws", "amazon web services"]),
    "GCP": ("cloud", ["gcp", "google cloud platform", "google cloud"]),
    "Azure": ("cloud", ["azure", "microsoft azure"]),
    "Docker": ("cloud", ["docker", "containers", "containerisation", "containerization"]),
    "Kubernetes": ("cloud", ["kubernetes", "k8s"]),
    "Terraform": ("cloud", ["terraform"]),
    "CI/CD": ("cloud", ["ci/cd", "continuous integration", "continuous delivery", "continuous deployment"]),
    "Linux": ("cloud", ["linux"]),
    "Git": ("cloud", ["git", "github", "gitlab"]),
    # Backend / APIs
    "FastAPI": ("backend", ["fastapi"]),
    "Django": ("backend", ["django"]),
    "Flask": ("backend", ["flask"]),
    "REST API": ("backend", ["rest api", "rest apis", "restful"]),
    "PostgreSQL": ("backend", ["postgresql", "postgres"]),
    "MySQL": ("backend", ["mysql"]),
    "MongoDB": ("backend", ["mongodb", "mongo"]),
    "Redis": ("backend", ["redis"]),
    "React": ("backend", ["react", "reactjs"]),
    "Node.js": ("backend", ["node.js", "nodejs", "node js"]),
    # Practice / governance
    "Agile": ("practice", ["agile", "scrum"]),
    "Stakeholder Management": ("practice", ["stakeholder management", "stakeholder engagement"]),
    "Data Governance": ("practice", ["data governance", "data quality"]),
    "A/B Testing": ("practice", ["a/b testing", "ab testing", "experimentation"]),
}

NEGATION_WORDS = {"no", "not", "never", "without", "lacking", "lack", "none"}

SECTION_HEADERS = {
    "experience": ["experience", "work experience", "employment", "professional experience"],
    "projects": ["projects", "project experience", "selected projects"],
    "skills": ["skills", "technical skills", "core skills", "technologies"],
    "education": ["education", "qualifications"],
    "summary": ["summary", "profile", "objective", "about"],
}


def _alias_pattern(alias: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", re.IGNORECASE)


_ALIAS_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (canonical, alias, _alias_pattern(alias))
    for canonical, (_category, aliases) in TAXONOMY.items()
    for alias in sorted(aliases, key=len, reverse=True)
]


def _is_negated(text: str, start: int) -> bool:
    """True if a negation word appears in the four words before the match."""
    window = text[max(0, start - 60):start].lower()
    words = re.findall(r"[a-z']+", window)
    return any(word in NEGATION_WORDS for word in words[-4:])


@dataclass
class SkillHit:
    skill: str
    category: str
    occurrences: int
    in_experience_section: bool


def split_sections(text: str) -> dict[str, str]:
    """Split resume text into rough sections by header lines."""
    sections: dict[str, list[str]] = {"other": []}
    current = "other"
    header_lookup = {
        header: name for name, headers in SECTION_HEADERS.items() for header in headers
    }
    for line in text.splitlines():
        stripped = line.strip().strip(":").strip("#").strip().lower()
        if stripped in header_lookup and len(line.strip()) < 60:
            current = header_lookup[stripped]
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return {name: "\n".join(lines) for name, lines in sections.items()}


def extract_skills(text: str) -> dict[str, SkillHit]:
    """Extract taxonomy skills mentioned positively in the text."""
    sections = split_sections(text)
    experience_text = (
        sections.get("experience", "") + "\n" + sections.get("projects", "")
    )
    hits: dict[str, SkillHit] = {}
    for canonical, _alias, pattern in _ALIAS_PATTERNS:
        count = 0
        for match in pattern.finditer(text):
            if not _is_negated(text, match.start()):
                count += 1
        if count == 0:
            continue
        if canonical in hits:
            hits[canonical].occurrences += count
            continue
        in_experience = any(
            not _is_negated(experience_text, m.start())
            for m in pattern.finditer(experience_text)
        )
        hits[canonical] = SkillHit(
            skill=canonical,
            category=TAXONOMY[canonical][0],
            occurrences=count,
            in_experience_section=in_experience,
        )
    return hits


def estimate_experience_years(text: str, current_year: int = 2026) -> float | None:
    """Estimate years of experience from explicit statements or date ranges."""
    explicit = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*years?(?:\s+of)?\s+(?:professional\s+)?experience",
        text,
        re.IGNORECASE,
    )
    if explicit:
        return max(float(value) for value in explicit)

    intervals: list[tuple[int, int]] = []
    range_pattern = re.compile(
        r"\b(19|20)(\d{2})\s*(?:-|–|—|to)\s*(present|current|now|(19|20)\d{2})\b",
        re.IGNORECASE,
    )
    for match in range_pattern.finditer(text):
        start = int(match.group(1) + match.group(2))
        end_token = match.group(3).lower()
        end = current_year if end_token in {"present", "current", "now"} else int(end_token)
        if 1970 <= start <= current_year and start <= end <= current_year + 1:
            intervals.append((start, end))
    if not intervals:
        return None
    intervals.sort()
    merged: list[list[int]] = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return float(sum(end - start for start, end in merged))


def count_quantified_bullets(text: str) -> int:
    """Count experience/project lines that carry a measurable result."""
    sections = split_sections(text)
    body = sections.get("experience", "") + "\n" + sections.get("projects", "")
    if not body.strip():
        body = text
    quantified = 0
    for line in body.splitlines():
        if re.search(r"\d+(?:\.\d+)?\s*(?:%|percent|x\b|k\b|m\b|hours?|days?|users?|records?)", line, re.IGNORECASE) or re.search(r"[$£€₹]\s*\d", line):
            quantified += 1
    return quantified


# ---------------------------------------------------------------------------
# Job description parsing
# ---------------------------------------------------------------------------

REQUIRED_MARKERS = ("required", "must have", "must-have", "essential", "minimum qualifications", "basic qualifications", "requirements")
PREFERRED_MARKERS = ("preferred", "nice to have", "nice-to-have", "bonus", "desired", "plus")


@dataclass
class JobDescription:
    required_skills: dict[str, int] = field(default_factory=dict)   # skill -> mentions
    preferred_skills: dict[str, int] = field(default_factory=dict)
    years_required: float | None = None


def parse_job_description(text: str) -> JobDescription:
    jd = JobDescription()
    years = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", text, re.IGNORECASE)
    if years:
        jd.years_required = max(float(value) for value in years)

    context = "required"
    for line in text.splitlines():
        lowered = line.lower()
        if any(marker in lowered for marker in PREFERRED_MARKERS):
            context = "preferred"
        elif any(marker in lowered for marker in REQUIRED_MARKERS):
            context = "required"
        for skill in extract_skills(line):
            target = jd.required_skills if context == "required" else jd.preferred_skills
            target[skill] = target.get(skill, 0) + 1
    # A skill listed as required anywhere wins over preferred.
    for skill in list(jd.preferred_skills):
        if skill in jd.required_skills:
            del jd.preferred_skills[skill]
    return jd


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

# Component weights out of 100. Components that do not apply to a given
# job description (for example no preferred skills listed) are dropped and
# the remaining weights are renormalised, which the breakdown reports.
WEIGHTS = {
    "required_coverage": 50.0,
    "preferred_coverage": 15.0,
    "experience_fit": 15.0,
    "evidence_depth": 10.0,
    "quantified_impact": 10.0,
}


@dataclass
class Analysis:
    score: float
    breakdown: dict[str, float]
    matched_required: list[str]
    missing_required: list[str]
    matched_preferred: list[str]
    missing_preferred: list[str]
    resume_years: float | None
    years_required: float | None
    quantified_bullets: int
    suggestions: list[str]
    skills_found: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def analyze(resume_text: str, jd_text: str, current_year: int = 2026) -> Analysis:
    resume_skills = extract_skills(resume_text)
    jd = parse_job_description(jd_text)
    resume_years = estimate_experience_years(resume_text, current_year)
    quantified = count_quantified_bullets(resume_text)

    matched_required = sorted(s for s in jd.required_skills if s in resume_skills)
    missing_required = sorted(
        (s for s in jd.required_skills if s not in resume_skills),
        key=lambda s: -jd.required_skills[s],
    )
    matched_preferred = sorted(s for s in jd.preferred_skills if s in resume_skills)
    missing_preferred = sorted(s for s in jd.preferred_skills if s not in resume_skills)

    components: dict[str, float] = {}  # component -> fraction 0..1
    if jd.required_skills:
        components["required_coverage"] = len(matched_required) / len(jd.required_skills)
    if jd.preferred_skills:
        components["preferred_coverage"] = len(matched_preferred) / len(jd.preferred_skills)
    if jd.years_required:
        if resume_years is None:
            components["experience_fit"] = 0.5  # unknown, neutral, flagged below
        else:
            components["experience_fit"] = min(1.0, resume_years / jd.years_required)
    if matched_required:
        depth = []
        for skill in matched_required:
            hit = resume_skills[skill]
            value = min(1.0, hit.occurrences / 2.0)
            if hit.in_experience_section:
                value = min(1.0, value + 0.25)
            depth.append(value)
        components["evidence_depth"] = sum(depth) / len(depth)
    components["quantified_impact"] = min(1.0, quantified / 3.0)

    total_weight = sum(WEIGHTS[name] for name in components) or 1.0
    breakdown = {
        name: round(WEIGHTS[name] / total_weight * 100.0 * fraction, 2)
        for name, fraction in components.items()
    }
    score = round(sum(breakdown.values()), 2)

    suggestions: list[str] = []
    for skill in missing_required:
        suggestions.append(
            f"Missing required skill: {skill}. If you have genuinely used it, "
            f"add a concrete example under Experience or Projects. If not, "
            f"build a small public project with {skill} before claiming it."
        )
    for skill in matched_required:
        hit = resume_skills[skill]
        if hit.occurrences == 1 and not hit.in_experience_section:
            suggestions.append(
                f"Weak evidence: {skill} appears only in a skills list. "
                f"Show where you used it and what it delivered."
            )
    if quantified < 3:
        suggestions.append(
            f"Only {quantified} quantified result(s) found. Add measurable "
            f"outcomes (for example accuracy, time saved, cost reduced) to "
            f"your strongest bullets."
        )
    if jd.years_required and resume_years is None:
        suggestions.append(
            "Years of experience could not be read from the resume. "
            "State it explicitly in the summary."
        )
    elif jd.years_required and resume_years is not None and resume_years < jd.years_required:
        suggestions.append(
            f"Experience gap: role asks for {jd.years_required:g}+ years, "
            f"resume shows about {resume_years:g}. Lead with depth and "
            f"relevant project evidence rather than inflating dates."
        )
    for skill in missing_preferred[:3]:
        suggestions.append(
            f"Preferred skill not shown: {skill}. Worth adding only if true."
        )

    return Analysis(
        score=score,
        breakdown=breakdown,
        matched_required=matched_required,
        missing_required=missing_required,
        matched_preferred=matched_preferred,
        missing_preferred=missing_preferred,
        resume_years=resume_years,
        years_required=jd.years_required,
        quantified_bullets=quantified,
        suggestions=suggestions,
        skills_found=sorted(resume_skills),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a resume against a job description.")
    parser.add_argument("resume", help="Path to resume text file")
    parser.add_argument("job_description", help="Path to job description text file")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a summary")
    args = parser.parse_args(argv)

    resume_text = Path(args.resume).read_text(encoding="utf-8")
    jd_text = Path(args.job_description).read_text(encoding="utf-8")
    result = analyze(resume_text, jd_text)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(f"Match score: {result.score}/100")
    for name, points in result.breakdown.items():
        print(f"  {name}: {points}")
    print(f"Matched required: {', '.join(result.matched_required) or 'none'}")
    print(f"Missing required: {', '.join(result.missing_required) or 'none'}")
    print("Suggestions:")
    for suggestion in result.suggestions:
        print(f"  - {suggestion}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
