#!/usr/bin/env python3
"""
Redrob Candidate Ranking Challenge — Offline Pre-Computation Pipeline.

Generates all artifacts needed by the ranker:
  - candidate_embeddings.npy
  - candidate_ids.pkl
  - candidate_features.pkl
  - candidate_metadata.pkl
  - jd_features.pkl

Run once offline; ranker only loads artifacts at inference time.
"""

import argparse
import json
import os
import pickle
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# ── JD Text ────────────────────────────────────────────────────────────────
JD_TEXT = (
    "Senior AI Engineer at Redrob AI. "
    "Redrob is a Series-A talent intelligence platform based in Pune / Noida, India (hybrid). "
    "We are building an intelligent candidate discovery and ranking system powered by "
    "embeddings-based retrieval, vector databases (Pinecone, Weaviate), ranking systems, "
    "large language models (LLMs), fine-tuning (LoRA, QLoRA), and evaluation frameworks "
    "using NDCG, MRR, and MAP metrics. "
    "We need someone who has production experience shipping end-to-end "
    "ranking, search, or recommendation systems at product companies — not pure research. "
    "You should have deep Python code quality, experience with dense retrieval and hybrid search, "
    "and a scrappy product-engineering attitude with deep ML depth. "
    "What matters: shipping real ML systems that serve users at scale, "
    "end-to-end ownership from data to deployment, and the ability to evaluate ranking quality. "
    "What does not matter: pure academic research without production impact, "
    "framework-only experience (just using scikit-learn APIs), "
    "consulting-only careers without product company exposure, and non-ML roles. "
    "The role requires proficiency with machine learning, deep learning, NLP, sentence transformers, "
    "embeddings, vector search, retrieval augmented generation (RAG), BERT, transformer architectures, "
    "LLMs, fine-tuning, learning-to-rank, recommendation systems, search, information retrieval, "
    "and evaluation using NDCG, MRR, MAP, and A/B testing. "
    "Key technologies include Python, PyTorch, TensorFlow, Pinecone, Weaviate, Qdrant, "
    "Milvus, OpenSearch, Elasticsearch, FAISS, hybrid search, dense retrieval, BM25, "
    "XGBoost, FastAPI, Flask, REST APIs, gRPC, Docker, Kubernetes, AWS, GCP, Azure, "
    "Spark, Kafka, Airflow, data pipelines, HuggingFace, OpenAI embeddings, BGE, E5, "
    "and prompt engineering. The ideal candidate thrives in a startup environment "
    "and is a shipper: they build, deploy, measure, and iterate fast."
)

# ── Constants ──────────────────────────────────────────────────────────────

# Title classification sets
ML_TITLES = {
    "ml engineer", "machine learning engineer", "senior machine learning engineer",
    "ai engineer", "senior ai engineer", "data scientist", "senior data scientist",
    "research engineer", "applied scientist", "nlp engineer", "deep learning engineer",
    "recommendation systems engineer", "search engineer", "ranking engineer",
    "senior software engineer (ml)",
}

DATA_TITLES = {
    "data engineer", "senior data engineer", "analytics engineer", "data analyst",
    "mlops engineer", "backend engineer", "senior backend engineer",
}

SOFTWARE_TITLES = {
    "software engineer", "senior software engineer", "full stack developer",
    "cloud engineer", "devops engineer", "java developer", ".net developer",
    "mobile developer", "frontend engineer", "qa engineer",
}

NON_TECH_TITLES = {
    "hr manager", "sales executive", "accountant", "content writer",
    "graphic designer", "marketing manager", "operations manager",
    "customer support", "project manager", "mechanical engineer",
    "civil engineer", "business analyst",
}

# Skills classification
CORE_AI_SKILLS = {
    "machine learning", "deep learning", "nlp", "natural language processing",
    "embeddings", "sentence transformers", "vector search", "rag",
    "retrieval augmented generation", "bert", "transformer", "llm",
    "large language models", "fine-tuning", "fine-tuning llms", "lora", "qlora",
    "peft", "ranking", "learning to rank", "recommendation systems", "search",
    "information retrieval", "ndcg", "mrr", "map", "evaluation", "a/b testing",
    "ab testing",
}

SUPPORTING_AI_SKILLS = {
    "python", "pytorch", "tensorflow", "pinecone", "weaviate", "qdrant",
    "milvus", "opensearch", "elasticsearch", "faiss", "hybrid search",
    "dense retrieval", "bm25", "xgboost", "fastapi", "flask", "rest api",
    "grpc", "docker", "kubernetes", "aws", "gcp", "azure", "spark", "kafka",
    "airflow", "data pipelines", "hugging face", "huggingface",
    "openai embeddings", "bge", "e5", "prompt engineering",
}

# Industry classification
PRODUCT_INDUSTRIES = {
    "Software", "SaaS", "Fintech", "E-commerce", "EdTech", "AI/ML",
    "Gaming", "AdTech", "HealthTech", "HealthTech AI", "AI Services",
    "Consumer Electronics", "Internet", "Food Delivery", "Conversational AI",
    "Insurance Tech",
}

CONSULTING_INDUSTRIES = {"IT Services", "Consulting"}

CONSULTING_COMPANIES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "l&t infotech", "mphasis", "hexaware",
}

# Location mapping
PREFERRED_LOCATIONS = {
    "pune", "noida", "hyderabad", "mumbai", "delhi", "gurgaon",
}

VIABLE_LOCATIONS = PREFERRED_LOCATIONS | {
    "bangalore", "chennai", "kolkata", "ahmedabad", "indore", "chandigarh",
    "kochi", "trivandrum", "bhubaneswar", "vizag", "coimbatore",
}

# Top-tier / good-tier education keywords
TOP_TIER_INSTITUTIONS = {"iit", "indian institute of technology", "bits pilani", "bits", "iiit", "nit", "nsit", "dtu", "delhi technological university"}
GOOD_TIER_INSTITUTIONS = {"vit", "srm", "manipal", "thapar", "pec", "lpu", "lovely professional university", "amity", "shiv nadar", "sn university"}
CS_DEGREE_FIELDS = {"computer science", "computer engineering", "software engineering", "information technology", "data science", "artificial intelligence", "machine learning"}

# Pre-computed lower-cased skill sets for performance
CORE_AI_SKILLS_LOWER = {s.lower() for s in CORE_AI_SKILLS}
SUPPORTING_AI_SKILLS_LOWER = {s.lower() for s in SUPPORTING_AI_SKILLS}

# Generic summary patterns for honeypot detection
GENERIC_SUMMARY_PATTERNS = [
    r"driving\s+outcomes\s+in\s+my\s+domain",
    r"built\s+strong\s+functional\s+expertise",
]

# Description signal keywords
PRODUCTION_ML_KEYWORDS = [
    "production", "deploy", "shipped", "launched", "live",
    "users", "scale", "pipeline", "experiment",
]
RANKING_SIGNAL_KEYWORDS = [
    "ranking", "rank", "rerank", "ndcg", "mrr", "map",
    "relevance", "search quality", "recommendation",
]
RETRIEVAL_SIGNAL_KEYWORDS = [
    "retrieval", "embedding", "vector search", "semantic search",
    "hybrid search", "bm25", "faiss", "pinecone", "elasticsearch",
]
LLM_SIGNAL_KEYWORDS = [
    "llm", "large language model", "fine-tun", "lora", "qlora",
    "rag", "prompt engineering", "generation", "transformer",
]

# ── Helpers ────────────────────────────────────────────────────────────────

def _safe_float(val: Any, default: float = 0.0) -> float:
    """Coerce to float, return default on failure."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    """Coerce to int, return default on failure."""
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _normalize_name(s: str) -> str:
    """Lower-case and strip a string for comparison."""
    return s.strip().lower()


def _contains_any_keyword(text: str, keywords: List[str]) -> bool:
    """Check if any keyword appears in text (case-insensitive)."""
    t = text.lower()
    return any(kw in t for kw in keywords)


# ── Build Rich Text ────────────────────────────────────────────────────────

def build_rich_text(candidate: dict) -> str:
    """Build rich text from candidate profile fields for embedding."""
    profile = candidate.get("profile", {})
    parts: List[str] = []

    for key in ("headline", "current_title", "current_company",
                "current_industry", "summary", "location"):
        val = profile.get(key, "")
        if val:
            parts.append(str(val))

    # Career history
    for role in candidate.get("career_history", []):
        for key in ("title", "company", "industry", "description"):
            val = role.get(key, "")
            if val:
                parts.append(str(val))

    # Skill names
    for skill in candidate.get("skills", []):
        name = skill.get("name", "")
        if name:
            parts.append(str(name))

    return " ".join(parts)


def _get_title_tier(title: str) -> Tuple[str, float]:
    """Classify a title into tier and return (tier_name, score)."""
    t = _normalize_name(title)

    # Check exact matches first
    if t in ML_TITLES:
        return "ml", 1.0
    if t in DATA_TITLES:
        return "data", 0.5
    if t in SOFTWARE_TITLES:
        return "sw", 0.2
    if t in NON_TECH_TITLES:
        return "non_tech", 0.0

    # Partial / keyword matching for Data+AI hybrid titles
    ml_keywords = {"ml", "ai", "machine learning", "data scientist",
                   "research", "scientist", "nlp", "deep learning",
                   "recommend", "search", "ranking"}
    data_keywords = {"data", "mlops", "analytics", "backend", "pipeline"}
    sw_keywords = {"software", "developer", "engineer", "full stack",
                   "cloud", "devops", "java", ".net", "mobile",
                   "frontend", "qa"}
    nontech_keywords = {"hr", "sales", "account", "content writ",
                        "graphic", "marketing", "operations",
                        "customer support", "project manag",
                        "mechanic", "civil", "business analyst"}

    # Check for ML keywords first (covers "Senior AI Engineer", etc.)
    if any(kw in t for kw in ml_keywords):
        return "ml", 1.0
    if any(kw in t for kw in data_keywords):
        return "data", 0.5
    if any(kw in t for kw in sw_keywords):
        return "sw", 0.2
    if any(kw in t for kw in nontech_keywords):
        return "non_tech", 0.0

    return "unknown", 0.1


def _classify_skills(skills: List[dict]) -> Dict[str, Any]:
    """Analyze skills: count core/supporting, endorsements, durations."""
    n_core = 0
    n_supporting = 0
    core_endorsements = 0
    support_endorsements = 0
    core_duration = 0
    support_duration = 0

    for skill in skills:
        name = _normalize_name(skill.get("name", ""))
        endorsements = _safe_int(skill.get("endorsements", 0))
        duration = _safe_int(skill.get("duration_months", 0))

        is_core = name in CORE_AI_SKILLS_LOWER
        is_support = name in SUPPORTING_AI_SKILLS_LOWER

        if is_core:
            n_core += 1
            core_endorsements += endorsements
            core_duration += duration
        if is_support:
            n_supporting += 1
            support_endorsements += endorsements
            support_duration += duration

    total_endorsements = sum(_safe_int(s.get("endorsements", 0)) for s in skills)
    total_durations = [_safe_int(s.get("duration_months", 0)) for s in skills]
    avg_skill_duration = np.mean(total_durations) if total_durations else 0.0

    return {
        "n_core_skills": n_core,
        "n_supporting_skills": n_supporting,
        "total_endorsements": total_endorsements,
        "avg_skill_duration": float(avg_skill_duration),
        "core_endorsements": core_endorsements,
        "support_endorsements": support_endorsements,
        "n_total_skills": len(skills),
    }


def _detect_keyword_stuffing(title_tier: str, title_score: float,
                              skill_stats: Dict[str, Any]) -> float:
    """Flag suspicious profiles: non-tech title but many AI skills."""
    if title_score <= 0.1 and (skill_stats["n_core_skills"] >= 3 or
                                skill_stats["n_supporting_skills"] >= 5):
        return 1.0
    return 0.0


def _analyze_career_history(candidate: dict) -> Dict[str, Any]:
    """Product vs consulting classification, ML role months, signals."""
    career = candidate.get("career_history", [])

    product_months = 0
    consulting_months = 0
    ml_role_months = 0
    total_months = 0

    has_production_ml = False
    has_ranking_signal = False
    has_retrieval_signal = False
    has_llm_signal = False
    n_product_companies = 0
    n_consulting_companies = 0

    ml_title_keywords = {"ml", "ai", "machine learning", "data scientist",
                         "nlp", "deep learning", "research", "scientist",
                         "recommend", "search", "ranking"}

    for role in career:
        dur = role.get("duration_months", 0)
        total_months += dur
        industry = role.get("industry", "")
        company = _normalize_name(role.get("company", ""))
        title = _normalize_name(role.get("title", ""))
        desc = (role.get("description") or "").lower()

        # Product vs consulting
        is_product_industry = (industry in PRODUCT_INDUSTRIES
                               and industry not in CONSULTING_INDUSTRIES)
        is_consulting_company = (company in CONSULTING_COMPANIES
                                 or industry in CONSULTING_INDUSTRIES)

        if is_product_industry:
            product_months += dur
            n_product_companies += 1
        if is_consulting_company:
            consulting_months += dur
            n_consulting_companies += 1

        # ML role check
        if any(kw in title for kw in ml_title_keywords):
            ml_role_months += dur

        # Description signals
        if _contains_any_keyword(desc, PRODUCTION_ML_KEYWORDS):
            has_production_ml = True
        if _contains_any_keyword(desc, RANKING_SIGNAL_KEYWORDS):
            has_ranking_signal = True
        if _contains_any_keyword(desc, RETRIEVAL_SIGNAL_KEYWORDS):
            has_retrieval_signal = True
        if _contains_any_keyword(desc, LLM_SIGNAL_KEYWORDS):
            has_llm_signal = True

    total_months = max(total_months, 1)  # avoid div-by-zero
    product_ratio = product_months / total_months
    consulting_ratio = consulting_months / total_months
    ml_role_ratio = ml_role_months / total_months

    consulting_only_flag = (consulting_ratio >= 0.8 and product_months == 0)

    return {
        "product_months": float(product_months),
        "consulting_months": float(consulting_months),
        "ml_role_months": float(ml_role_months),
        "total_career_months": float(total_months),
        "product_ratio": float(product_ratio),
        "consulting_ratio": float(consulting_ratio),
        "ml_role_ratio": float(ml_role_ratio),
        "has_production_ml": float(has_production_ml),
        "has_ranking_signal": float(has_ranking_signal),
        "has_retrieval_signal": float(has_retrieval_signal),
        "has_llm_signal": float(has_llm_signal),
        "consulting_only_flag": float(consulting_only_flag),
        "n_product_companies": n_product_companies,
        "n_consulting_companies": n_consulting_companies,
        "n_roles": len(career),
    }


def _score_experience(years: Optional[float]) -> float:
    """Score years of experience alignment. Ideal range 5-9 years."""
    if years is None:
        return 0.3  # neutral unknown
    y = float(years)
    if 5.0 <= y <= 9.0:
        return 1.0
    elif 4.0 <= y < 5.0:
        return 0.7
    elif 9.0 < y <= 12.0:
        return 0.6
    elif y < 4.0:
        # linear 0 to 0.6
        return max(0.0, min(0.6, (y / 4.0) * 0.6))
    else:
        # >12: decay
        return max(0.1, 0.6 - (y - 12.0) * 0.05)


def _score_location(location: str, country: str) -> Dict[str, float]:
    """Score location alignment with preferred/viable/international."""
    loc_lower = _normalize_name(location)

    # Check for specific cities in the preference list
    for city in PREFERRED_LOCATIONS:
        if city in loc_lower:
            return {"location_score": 1.0, "location_tier": "preferred"}
    for city in VIABLE_LOCATIONS:
        if city in loc_lower:
            return {"location_score": 0.7, "location_tier": "viable"}

    country_lower = _normalize_name(country)
    if "india" in country_lower or "india" in loc_lower:
        return {"location_score": 0.4, "location_tier": "india"}
    return {"location_score": 0.1, "location_tier": "international"}


def _score_education(education: List[dict]) -> Dict[str, Any]:
    """Extract education features: top-tier, good-tier, CS degree."""
    has_top_tier = False
    has_good_tier = False
    has_cs_degree = False
    max_tier = "unknown"
    tier_scores = {"tier_1": 1.0, "tier_2": 0.7, "tier_3": 0.4, "tier_4": 0.1,
                   "unknown": 0.0}

    for edu in education:
        institution = _normalize_name(edu.get("institution", ""))
        field_of_study = _normalize_name(edu.get("field_of_study", ""))
        tier = edu.get("tier", "unknown")

        # Check by tier field
        if tier == "tier_1" or tier == "tier_2":
            has_good_tier = True
        if tier == "tier_1":
            has_top_tier = True

        # Fallback: check institution name
        for kw in TOP_TIER_INSTITUTIONS:
            if kw in institution:
                has_top_tier = True
                has_good_tier = True
                break
        if not has_good_tier:
            for kw in GOOD_TIER_INSTITUTIONS:
                if kw in institution:
                    has_good_tier = True
                    break

        # CS degree check
        for kw in CS_DEGREE_FIELDS:
            if kw in field_of_study:
                has_cs_degree = True
                break

        # Track best tier
        if tier_scores.get(tier, 0) > tier_scores.get(max_tier, 0):
            max_tier = tier

    return {
        "has_top_tier_edu": float(has_top_tier),
        "has_good_tier_edu": float(has_good_tier),
        "has_cs_degree": float(has_cs_degree),
        "best_edu_tier": max_tier,
        "edu_tier_score": tier_scores.get(max_tier, 0.0),
        "n_degrees": len(education),
    }


def _score_behavioral(redrob: dict) -> Dict[str, Any]:
    """Extract behavioral signal features from redrob_signals."""
    response_rate = _safe_float(redrob.get("recruiter_response_rate", 0))
    open_to_work = float(redrob.get("open_to_work_flag", False))
    notice_period = _safe_int(redrob.get("notice_period_days", 90))

    # Notice period fit
    if notice_period <= 30:
        notice_fit = 1.0
    elif notice_period <= 60:
        notice_fit = 0.7
    elif notice_period <= 90:
        notice_fit = 0.4
    else:
        notice_fit = 0.1

    # Github score (0-100 or -1 for no github)
    gh_raw = _safe_float(redrob.get("github_activity_score", -1), default=-1)
    if gh_raw >= 0:
        github_normalized = gh_raw / 100.0  # normalize to 0-1
    else:
        github_normalized = 0.0

    willing_to_relocate = float(redrob.get("willing_to_relocate", False))

    interview_comp = _safe_float(redrob.get("interview_completion_rate", 0))

    profile_completeness = _safe_float(
        redrob.get("profile_completeness_score", 0)
    ) / 100.0  # normalize 0-100 → 0-1

    verified_email = float(redrob.get("verified_email", False))
    verified_phone = float(redrob.get("verified_phone", False))
    verified_contact = (verified_email + verified_phone) / 2.0

    # Additional engagement signals
    search_appearance = _safe_int(redrob.get("search_appearance_30d", 0))
    saved_by_recruiters = _safe_int(redrob.get("saved_by_recruiters_30d", 0))
    profile_views = _safe_int(redrob.get("profile_views_received_30d", 0))
    connection_count = _safe_int(redrob.get("connection_count", 0))
    endorsements_received = _safe_int(redrob.get("endorsements_received", 0))

    # Offer acceptance rate (-1 if none)
    offer_acceptance = _safe_float(redrob.get("offer_acceptance_rate", -1), default=-1)

    return {
        "response_rate": float(response_rate),
        "open_to_work": float(open_to_work),
        "notice_period_days": notice_period,
        "notice_period_fit": float(notice_fit),
        "github_activity_score": float(gh_raw),
        "github_normalized": float(github_normalized),
        "willing_to_relocate": float(willing_to_relocate),
        "interview_completion_rate": float(interview_comp),
        "profile_completeness": float(profile_completeness),
        "verified_contact": float(verified_contact),
        "verified_email": float(verified_email),
        "verified_phone": float(verified_phone),
        "search_appearance_30d": search_appearance,
        "saved_by_recruiters_30d": saved_by_recruiters,
        "profile_views_30d": profile_views,
        "connection_count": connection_count,
        "endorsements_received": endorsements_received,
        "offer_acceptance_rate": float(offer_acceptance),
    }


def _detect_honeypot(candidate: dict) -> Dict[str, Any]:
    """Detect fake/generic profiles via timeline gaps and generic summaries."""
    profile = candidate.get("profile", {})
    stated_years = _safe_float(profile.get("years_of_experience", 0))
    career = candidate.get("career_history", [])
    computed_months = sum(r.get("duration_months", 0) for r in career)
    computed_years = computed_months / 12.0

    timeline_gap = abs(stated_years - computed_years)
    timeline_consistent = 1.0 if timeline_gap <= 3.0 else 0.0

    summary = (profile.get("summary") or "").lower()
    summary_is_generic = 0.0
    for pattern in GENERIC_SUMMARY_PATTERNS:
        if re.search(pattern, summary):
            summary_is_generic = 1.0
            break

    return {
        "stated_years": float(stated_years),
        "computed_years": float(computed_years),
        "timeline_gap_years": float(timeline_gap),
        "timeline_consistent": float(timeline_consistent),
        "summary_is_generic": float(summary_is_generic),
    }


def _check_country(country: str) -> Dict[str, Any]:
    """Country-related features."""
    c = _normalize_name(country)
    return {
        "country_india": 1.0 if "india" in c else 0.0,
    }


# ── Main Feature Extraction ────────────────────────────────────────────────

def extract_structured_features(candidate: dict) -> Dict[str, Any]:
    """
    Extract a comprehensive flat feature dictionary from a candidate record.

    All values are native Python types (float, int, bool, str) for pickle.
    """
    features: Dict[str, Any] = {}
    profile = candidate.get("profile", {})
    redrob = candidate.get("redrob_signals", {})
    title = profile.get("current_title", "")
    summary = profile.get("summary", "")
    location = profile.get("location", "")
    country = profile.get("country", "")
    years = profile.get("years_of_experience")

    # ── a) Title relevance ──
    title_tier, title_score = _get_title_tier(title)
    features["title_tier"] = title_tier
    features["title_score"] = float(title_score)

    # ── b) Skills analysis ──
    skill_stats = _classify_skills(candidate.get("skills", []))
    features.update(skill_stats)

    # ── c) Keyword stuffing detection ──
    features["keyword_stuffer"] = _detect_keyword_stuffing(
        title_tier, title_score, skill_stats
    )

    # ── d) Career history analysis ──
    career_stats = _analyze_career_history(candidate)
    features.update(career_stats)

    # ── e) Experience alignment ──
    features["experience_alignment_score"] = _score_experience(years)

    # ── f) Location alignment ──
    loc_info = _score_location(location, country)
    features.update(loc_info)

    # ── g) Education ──
    edu_info = _score_education(candidate.get("education", []))
    features.update(edu_info)

    # ── h) Behavioral signals ──
    behavioral = _score_behavioral(redrob)
    features.update(behavioral)

    # ── i) Honeypot detection ──
    honeypot = _detect_honeypot(candidate)
    features.update(honeypot)

    # ── j) Country check ──
    country_info = _check_country(country)
    features.update(country_info)

    # ── Additional derived/composite features ──

    # Skill depth score: combines core skills + endorsements + durations
    skill_depth = (
        features["n_core_skills"] * 2.0
        + features["core_endorsements"] * 0.01
        + min(features["avg_skill_duration"], 60.0) * 0.01
    )
    features["skill_depth_score"] = float(skill_depth)

    # Product + ML experience composite
    product_ml_score = (
        features["product_ratio"] * 0.4
        + features["ml_role_ratio"] * 0.4
        + features["has_production_ml"] * 0.2
    )
    features["product_ml_score"] = float(product_ml_score)

    # Signal density: how many of the key signals are present
    signal_density = (
        features["has_production_ml"]
        + features["has_ranking_signal"]
        + features["has_retrieval_signal"]
        + features["has_llm_signal"]
    ) / 4.0
    features["signal_density"] = float(signal_density)

    # Overall hard-skills score (weighted combination)
    hard_skills_score = (
        features["title_score"] * 0.25
        + min(features["n_core_skills"] / 8.0, 1.0) * 0.20
        + features["product_ml_score"] * 0.20
        + features["experience_alignment_score"] * 0.10
        + features["signal_density"] * 0.15
        + features["has_cs_degree"] * 0.05
        + features["edu_tier_score"] * 0.05
    )
    features["hard_skills_score"] = float(hard_skills_score)

    # Penalty factors
    features["penalty_consulting"] = features["consulting_only_flag"]
    features["penalty_stuffer"] = features["keyword_stuffer"]
    features["penalty_generic"] = features["summary_is_generic"]

    # Current company is consulting
    current_company_name = _normalize_name(profile.get("current_company", ""))
    current_industry = profile.get("current_industry", "")
    features["current_is_consulting"] = float(
        current_company_name in CONSULTING_COMPANIES
        or current_industry in CONSULTING_INDUSTRIES
    )

    # Raw profile text for metadata
    features["headline"] = str(profile.get("headline", ""))
    features["current_title"] = str(title)
    features["current_company"] = str(profile.get("current_company", ""))
    features["current_industry"] = str(current_industry)
    features["location_raw"] = str(location)
    features["country_raw"] = str(country)
    features["years_of_experience"] = float(years) if years is not None else 0.0
    features["summary_text"] = str(summary)

    return features


# ── Metadata for Reasoning Generation ──────────────────────────────────────

def extract_metadata(candidate: dict) -> Dict[str, Any]:
    """Extract metadata used for reasoning / explanation generation."""
    profile = candidate.get("profile", {})

    return {
        "name": profile.get("anonymized_name", ""),
        "headline": profile.get("headline", ""),
        "current_title": profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""),
        "current_industry": profile.get("current_industry", ""),
        "location": profile.get("location", ""),
        "country": profile.get("country", ""),
        "years_of_experience": profile.get("years_of_experience"),
        "summary": profile.get("summary", ""),
        "career_history": candidate.get("career_history", []),
        "education": candidate.get("education", []),
        "skills": [s.get("name", "") for s in candidate.get("skills", [])],
        "certifications": candidate.get("certifications", []),
        "languages": candidate.get("languages", []),
    }


# ── Main Pipeline ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Redrob Offline Pre-Computation Pipeline"
    )
    parser.add_argument(
        "--candidates",
        type=str,
        required=True,
        help="Path to candidates.jsonl file",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts",
        help="Output directory for artifacts",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for SentenceTransformer encoding",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of candidates (for testing)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        print(f"Error: candidates file not found: {candidates_path}", file=sys.stderr)
        sys.exit(1)

    # ── 1. Load candidates ─────────────────────────────────────────────
    print("=" * 60)
    print("Redrob Pre-Computation Pipeline")
    print("=" * 60)
    print(f"Input:  {candidates_path}")
    print(f"Output: {out_dir.resolve()}")
    print("-" * 60)

    print("Loading candidates...")
    candidates = []
    with open(candidates_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            candidates.append(json.loads(line))
            if args.limit and len(candidates) >= args.limit:
                break

    n = len(candidates)
    print(f"Loaded {n} candidates.")

    # ── 2. Build rich texts ────────────────────────────────────────────
    print("\nBuilding rich text representations...")
    texts = []
    candidate_ids = []
    for cand in tqdm(candidates, desc="Building texts", unit="cand"):
        texts.append(build_rich_text(cand))
        candidate_ids.append(cand["candidate_id"])

    # (also embed the JD)
    texts_all = texts + [JD_TEXT]
    candidate_ids_all = candidate_ids + ["JD_TEXT"]
    n_all = len(texts_all)

    # ── 3. Compute embeddings ──────────────────────────────────────────
    print("\nLoading SentenceTransformer (all-MiniLM-L6-v2)...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"Computing embeddings for {n_all} texts (batch_size={args.batch_size})...")
    embeddings_all = model.encode(
        texts_all,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=False,  # keep raw for similarity computation
        convert_to_numpy=True,
    )

    # Split: candidates vs JD
    candidate_embeddings = embeddings_all[:n].astype(np.float32)
    jd_embedding = embeddings_all[n].astype(np.float32)

    print(f"Candidate embeddings shape: {candidate_embeddings.shape}")
    print(f"JD embedding shape:         {jd_embedding.shape}")

    # ── 4. Extract structured features and metadata ────────────────────
    print("\nExtracting structured features and metadata...")

    candidate_features: Dict[str, Dict[str, Any]] = {}
    candidate_metadata: Dict[str, Dict[str, Any]] = {}

    for cand in tqdm(candidates, desc="Extracting features", unit="cand"):
        cid = cand["candidate_id"]
        candidate_features[cid] = extract_structured_features(cand)
        candidate_metadata[cid] = extract_metadata(cand)

    # JD features (placeholder — can be extended)
    jd_features = {
        "jd_text": JD_TEXT,
        "embedding_dim": int(jd_embedding.shape[0]),
    }

    # ── 5. Save artifacts ──────────────────────────────────────────────
    print("\nSaving artifacts...")

    # Candidate embeddings (.npy)
    emb_path = out_dir / "candidate_embeddings.npy"
    np.save(emb_path, candidate_embeddings)
    print(f"  ✓ {emb_path} ({candidate_embeddings.shape})")

    # Candidate IDs (.pkl)
    ids_path = out_dir / "candidate_ids.pkl"
    with open(ids_path, "wb") as fh:
        pickle.dump(candidate_ids, fh)
    print(f"  ✓ {ids_path} ({len(candidate_ids)} items)")

    # Candidate features (.pkl)
    feat_path = out_dir / "candidate_features.pkl"
    with open(feat_path, "wb") as fh:
        pickle.dump(candidate_features, fh)
    print(f"  ✓ {feat_path} ({len(candidate_features)} items)")
    # Print feature names for verification
    if candidate_features:
        sample_cid = next(iter(candidate_features))
        print(f"    Example features for {sample_cid}:")
        for k, v in sorted(candidate_features[sample_cid].items()):
            print(f"      {k}: {v}")

    # Candidate metadata (.pkl)
    meta_path = out_dir / "candidate_metadata.pkl"
    with open(meta_path, "wb") as fh:
        pickle.dump(candidate_metadata, fh)
    print(f"  ✓ {meta_path} ({len(candidate_metadata)} items)")

    # JD features (.pkl)
    jd_path = out_dir / "jd_features.pkl"
    with open(jd_path, "wb") as fh:
        pickle.dump(jd_features, fh)
    print(f"  ✓ {jd_path}")

    # Also save JD embedding separately for convenience
    jd_emb_path = out_dir / "jd_embedding.npy"
    np.save(jd_emb_path, jd_embedding)
    print(f"  ✓ {jd_emb_path} ({jd_embedding.shape})")

    # ── 6. Summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Pre-Computation Complete")
    print("=" * 60)
    print(f"  Candidates processed: {n}")
    print(f"  Embedding dimension:  {candidate_embeddings.shape[1]}")
    print(f"  Feature count:        {len(candidate_features)} candidates "
          f"x {len(next(iter(candidate_features.values())))} features")
    print(f"  Artifacts saved to:   {out_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
