"""Deterministic synthetic resumes and job descriptions.

No real personal data anywhere: names are placeholders, employers are
fictional, and every skill label is known by construction, which is what
makes honest precision/recall measurement possible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# Alias surface forms a real resume might use instead of the canonical name.
SURFACE_FORMS: dict[str, list[str]] = {
    "scikit-learn": ["scikit-learn", "sklearn"],
    "Kubernetes": ["Kubernetes", "k8s"],
    "GCP": ["GCP", "Google Cloud"],
    "AWS": ["AWS", "Amazon Web Services"],
    "Spark": ["Spark", "PySpark"],
    "Power BI": ["Power BI", "PowerBI"],
    "PostgreSQL": ["PostgreSQL", "Postgres"],
    "Node.js": ["Node.js", "NodeJS"],
    "LLM": ["LLM", "large language models"],
    "RAG": ["RAG", "retrieval-augmented generation"],
    "ETL": ["ETL", "data pipelines"],
    "CI/CD": ["CI/CD", "continuous integration"],
}

ROLES: dict[str, dict[str, list[str]]] = {
    "Data Scientist": {
        "required": ["Python", "SQL", "Machine Learning", "scikit-learn", "Statistics", "Pandas"],
        "preferred": ["PyTorch", "XGBoost", "Power BI", "A/B Testing"],
        "pool": ["Python", "SQL", "Machine Learning", "scikit-learn", "Statistics", "Pandas",
                 "NumPy", "PyTorch", "TensorFlow", "XGBoost", "NLP", "Power BI", "Tableau",
                 "Excel", "A/B Testing", "Model Evaluation", "Git", "Docker"],
    },
    "Data Engineer": {
        "required": ["Python", "SQL", "Spark", "Airflow", "ETL", "Data Warehousing"],
        "preferred": ["Kafka", "dbt", "BigQuery", "Terraform"],
        "pool": ["Python", "SQL", "Spark", "Airflow", "ETL", "Data Warehousing", "Kafka",
                 "dbt", "BigQuery", "Snowflake", "AWS", "GCP", "Docker", "Kubernetes",
                 "Terraform", "Data Governance", "Git", "Linux"],
    },
    "ML Engineer": {
        "required": ["Python", "PyTorch", "Machine Learning", "Docker", "MLOps", "REST API"],
        "preferred": ["Kubernetes", "LLM", "RAG", "LangGraph"],
        "pool": ["Python", "PyTorch", "TensorFlow", "Machine Learning", "Deep Learning",
                 "Docker", "Kubernetes", "MLOps", "REST API", "FastAPI", "LLM", "RAG",
                 "LangChain", "LangGraph", "AWS", "GCP", "CI/CD", "Git", "Model Evaluation"],
    },
    "Backend Engineer": {
        "required": ["Java", "SQL", "REST API", "PostgreSQL", "Docker", "Git"],
        "preferred": ["Kubernetes", "Kafka", "Redis", "AWS"],
        "pool": ["Java", "Python", "SQL", "REST API", "PostgreSQL", "MySQL", "MongoDB",
                 "Redis", "Docker", "Kubernetes", "Kafka", "AWS", "CI/CD", "Git",
                 "Linux", "JavaScript", "TypeScript", "React", "Node.js"],
    },
}


@dataclass
class SyntheticResume:
    text: str
    true_skills: set[str]
    role: str
    strength: str  # "strong" or "weak" against the role's required skills


def _surface(skill: str, rng: random.Random) -> str:
    forms = SURFACE_FORMS.get(skill, [skill])
    return rng.choice(forms)


def make_job_description(role: str, years: int = 5) -> str:
    spec = ROLES[role]
    required = "\n".join(f"- {skill}" for skill in spec["required"])
    preferred = "\n".join(f"- {skill}" for skill in spec["preferred"])
    return (
        f"{role}\n\n"
        f"We are hiring a {role} with {years}+ years of experience.\n\n"
        f"Required skills:\n{required}\n\n"
        f"Preferred skills:\n{preferred}\n"
    )


def make_resume(role: str, strength: str, rng: random.Random) -> SyntheticResume:
    spec = ROLES[role]
    required = spec["required"]
    if strength == "strong":
        chosen_required = rng.sample(required, k=rng.randint(5, len(required)))
    else:
        chosen_required = rng.sample(required, k=rng.randint(0, 2))
    extras = rng.sample(
        [s for s in spec["pool"] if s not in chosen_required],
        k=rng.randint(2, 5),
    )
    true_skills = set(chosen_required) | set(extras)
    years = rng.randint(6, 12) if strength == "strong" else rng.randint(1, 4)

    skill_lines = ", ".join(_surface(s, rng) for s in sorted(true_skills))
    bullets = []
    for skill in rng.sample(sorted(true_skills), k=min(3, len(true_skills))):
        metric = rng.choice(["18%", "32%", "4 hours", "250k records", "12%"])
        bullets.append(
            f"- Built a system using {_surface(skill, rng)} that improved "
            f"throughput by {metric}."
        )
    # Occasionally add a negated mention that must NOT be extracted.
    negated = [s for s in spec["pool"] if s not in true_skills]
    negation_line = ""
    if negated and rng.random() < 0.35:
        negation_line = f"\nNote: no experience with {_surface(rng.choice(negated), rng)} yet."

    text = (
        f"Candidate Example\n"
        f"Summary\n{role} with {years} years of experience.{negation_line}\n\n"
        f"Skills\n{skill_lines}\n\n"
        f"Experience\nEngineer, Fictional Company, {2026 - years} - present\n"
        + "\n".join(bullets)
        + "\n\nEducation\nBachelor degree, Example University\n"
    )
    return SyntheticResume(text=text, true_skills=true_skills, role=role, strength=strength)


def generate_dataset(per_role_strength: int = 30, seed: int = 42) -> list[SyntheticResume]:
    rng = random.Random(seed)
    dataset: list[SyntheticResume] = []
    for role in ROLES:
        for strength in ("strong", "weak"):
            for _ in range(per_role_strength):
                dataset.append(make_resume(role, strength, rng))
    return dataset
