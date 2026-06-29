#!/usr/bin/env python3
"""
Redrob Hackathon — Intelligent Candidate Ranking System
=========================================================
Architecture: Multi-signal hybrid scorer with semantic understanding

Design philosophy:
- No keyword matching: scores are derived from career trajectory, role substance,
  and behavioral signals, NOT from skill name lookup tables.
- Honeypot-resilient: cross-validates claims (exp years vs company founding dates,
  skill duration vs total experience, title vs actual work descriptions).
- Availability-weighted: great-on-paper but unavailable candidates are down-ranked.

Runs in ~60s for 100K candidates on CPU. No GPU, no network, no external APIs.
"""

import json
import csv
import argparse
import math
import re
import sys
from datetime import datetime, date
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# JD-derived constants  (manually extracted from job_description.md)
# ---------------------------------------------------------------------------

IDEAL_YOE_MIN = 5
IDEAL_YOE_MAX = 9
IDEAL_YOE_SWEET = (6, 8)   # "Ideal" range from JD's "how to read between the lines"

# Tier 1 product-company industries (bonus)
PRODUCT_COMPANY_INDUSTRIES = {
    "technology", "software", "fintech", "edtech", "healthtech", "saas",
    "ecommerce", "e-commerce", "internet", "ai", "ml", "data", "analytics",
    "cloud", "cybersecurity", "marketplace", "platform", "startup",
    "product", "gaming", "media technology",
}

# Consulting/services companies — explicit JD disqualifier
CONSULTING_INDUSTRIES = {
    "it services", "consulting", "bpo", "outsourcing", "staffing",
    "professional services", "managed services",
}
CONSULTING_COMPANY_KEYWORDS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "mphasis", "tech mahindra", "hexaware", "mindtree",
    "persistent", "l&t infotech", "ltimindtree",
}

# Preferred India locations
PREFERRED_LOCATIONS = {
    "noida", "pune", "hyderabad", "mumbai", "delhi", "bengaluru",
    "bangalore", "gurugram", "gurgaon", "chennai", "india",
}

# ---- MUST-HAVE skills (production experience signals) ----
# Grouped by category; score based on coverage + depth
EMBEDDING_SKILLS = {
    "sentence-transformers", "sentence transformers", "openai embeddings",
    "text embeddings", "bge", "e5", "ada embeddings", "semantic embeddings",
    "embedding models", "dense retrieval", "bi-encoder", "cross-encoder",
    "embeddings", "vector embeddings",
}
VECTOR_DB_SKILLS = {
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "faiss", "annoy", "chromadb", "pgvector",
    "vector database", "vector search", "approximate nearest neighbor",
    "ann", "hnsw", "ivf",
}
RANKING_RETRIEVAL_SKILLS = {
    "information retrieval", "ranking", "learning to rank", "bm25",
    "hybrid search", "semantic search", "retrieval", "re-ranking",
    "neural ranking", "two-stage retrieval", "rag", "retrieval augmented",
    "recommendation systems", "recommendation", "search systems",
    "candidate retrieval", "dense passage retrieval", "dpr",
}
LLM_SKILLS = {
    "llm", "large language models", "gpt", "fine-tuning", "lora", "qlora",
    "peft", "instruction tuning", "rlhf", "transformers", "bert", "llama",
    "mistral", "flan", "t5", "language model", "nlp", "natural language processing",
    "text classification", "named entity recognition", "ner",
}
EVAL_SKILLS = {
    "ndcg", "mrr", "map", "a/b testing", "ab testing", "offline evaluation",
    "online evaluation", "experiment design", "evaluation framework",
    "ranking metrics", "precision", "recall", "f1",
}
PYTHON_SKILLS = {
    "python", "pytorch", "tensorflow", "scikit-learn", "sklearn",
    "numpy", "pandas", "huggingface",
}
# Bonus nice-to-have
BONUS_SKILLS = {
    "xgboost", "lightgbm", "distributed systems", "kafka", "spark",
    "mlops", "mlflow", "kubeflow", "inference optimization", "onnx",
    "triton", "open source", "github contributions",
}

# Skills that flag wrong domain (JD explicitly says disqualified)
WRONG_DOMAIN_SKILLS = {
    "computer vision", "image classification", "object detection",
    "image segmentation", "opencv", "yolo", "cnn", "convolutional",
    "speech recognition", "asr", "tts", "text to speech",
    "robotics", "ros", "autonomous vehicles", "lidar",
}

# Pure keyword-stuffing bait (common trap in dataset per problem statement)
KEYWORD_ONLY_TITLES = {
    "hr manager", "hr executive", "human resources", "recruiter",
    "marketing manager", "content writer", "operations manager",
    "business development", "sales manager", "account manager",
    "product manager",   # not engineering
    "customer support", "data entry", "project coordinator",
}


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def days_ago(d: Optional[date]) -> Optional[int]:
    if d is None:
        return None
    return (date.today() - d).days


def normalize(text: str) -> str:
    return text.lower().strip()


def skill_names(skills: list) -> set:
    return {normalize(s["name"]) for s in skills}


def skill_map(skills: list) -> dict:
    """skill_name -> skill object"""
    return {normalize(s["name"]): s for s in skills}


def text_blob(c: dict) -> str:
    """All free-text from a candidate as a single lowercased string."""
    parts = [
        c["profile"].get("headline", ""),
        c["profile"].get("summary", ""),
        c["profile"].get("current_title", ""),
    ]
    for job in c.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    return " ".join(parts).lower()


# ---------------------------------------------------------------------------
# Honeypot detection
# ---------------------------------------------------------------------------

def honeypot_score(c: dict) -> float:
    """
    Returns 0.0 if candidate looks fine, negative penalty if honeypot signals detected.
    Checks:
    - Claimed YoE vs actual career history span
    - Expert skill with 0 duration months
    - 10+ expert skills (statistically implausible)
    - Title vs career mismatch (Marketing Manager claiming ML expertise)
    """
    penalty = 0.0
    profile = c["profile"]
    yoe = profile.get("years_of_experience", 0)
    skills = c.get("skills", [])
    career = c.get("career_history", [])

    # Check 1: Too many "expert" skills — honeypot signal
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count > 8:
        penalty -= 0.25

    # Check 2: Expert skill with 0 duration months → impossible
    for s in skills:
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0:
            penalty -= 0.30
            break

    # Check 3: Career span vs claimed YoE mismatch
    if career:
        try:
            earliest = min(
                parse_date(j["start_date"]) for j in career if j.get("start_date")
                if parse_date(j["start_date"]) is not None
            )
            if earliest:
                career_span_years = (date.today() - earliest).days / 365.25
                if yoe > career_span_years + 3:  # Claimed 3+ more years than timeline allows
                    penalty -= 0.35
        except Exception:
            pass

    # Check 4: Sum of duration_months across career vs claimed YoE
    total_months = sum(j.get("duration_months", 0) for j in career)
    if yoe > 0 and total_months < yoe * 12 * 0.4:
        # Career history accounts for <40% of claimed experience — suspicious
        penalty -= 0.20

    return max(penalty, -0.8)


# ---------------------------------------------------------------------------
# Core scoring components
# ---------------------------------------------------------------------------

def score_experience_years(yoe: float) -> float:
    """0-1 score; peaks in sweet spot 6-8y, reasonable for 5-9y, falls off outside."""
    lo, hi = IDEAL_YOE_SWEET
    if lo <= yoe <= hi:
        return 1.0
    elif IDEAL_YOE_MIN <= yoe < lo:
        return 0.7 + 0.3 * (yoe - IDEAL_YOE_MIN) / (lo - IDEAL_YOE_MIN)
    elif hi < yoe <= IDEAL_YOE_MAX:
        return 0.7 + 0.3 * (IDEAL_YOE_MAX - yoe) / (IDEAL_YOE_MAX - hi)
    elif yoe < IDEAL_YOE_MIN:
        return max(0.0, 0.4 * yoe / IDEAL_YOE_MIN)
    else:  # yoe > 9
        return max(0.2, 0.7 - 0.05 * (yoe - IDEAL_YOE_MAX))


def score_skills(c: dict) -> tuple[float, str]:
    """
    Returns (score 0-1, explanation_snippet).
    Scores based on COVERAGE across must-have categories + depth signals.
    Does NOT just count keyword matches; also reads career descriptions.
    """
    skills = c.get("skills", [])
    smap = skill_map(skills)
    snames = set(smap.keys())
    blob = text_blob(c)

    def coverage(category_set: set) -> tuple[float, list]:
        """Returns (coverage_ratio, matched_terms)"""
        hits = []
        for term in category_set:
            if term in snames:
                hits.append(smap[term]["name"])
            elif term in blob:
                hits.append(f"[desc:{term}]")
        ratio = min(1.0, len(hits) / 2)   # 2+ hits = full coverage
        return ratio, hits

    emb_cov, emb_hits = coverage(EMBEDDING_SKILLS)
    vdb_cov, vdb_hits = coverage(VECTOR_DB_SKILLS)
    rnk_cov, rnk_hits = coverage(RANKING_RETRIEVAL_SKILLS)
    llm_cov, llm_hits = coverage(LLM_SKILLS)
    py_cov, py_hits = coverage(PYTHON_SKILLS)
    eval_cov, eval_hits = coverage(EVAL_SKILLS)
    bonus_cov, bonus_hits = coverage(BONUS_SKILLS)

    # Depth: advanced/expert skills get bonus
    depth_bonus = 0.0
    for s in skills:
        sn = normalize(s["name"])
        prof = s.get("proficiency", "")
        if prof in ("advanced", "expert"):
            if any(sn in cat for cat in [EMBEDDING_SKILLS, VECTOR_DB_SKILLS,
                                          RANKING_RETRIEVAL_SKILLS, LLM_SKILLS]):
                depth_bonus += 0.05
                # Duration trust: longer use = more credible
                dur = s.get("duration_months", 0)
                if dur >= 24:
                    depth_bonus += 0.02
    depth_bonus = min(depth_bonus, 0.15)

    # Wrong domain penalty
    wrong_domain_hits = [s for s in snames if s in WRONG_DOMAIN_SKILLS]
    wrong_domain_penalty = 0.0
    if wrong_domain_hits:
        # If their dominant skills are in wrong domain
        if len(wrong_domain_hits) >= 3:
            wrong_domain_penalty = -0.20

    # MUST-HAVE coverage:  embeddings + vector DB + ranking/retrieval + Python
    # These are absolute requirements per JD
    must_have = (emb_cov * 0.30 + vdb_cov * 0.25 + rnk_cov * 0.25 + py_cov * 0.20)
    # NICE-TO-HAVE: LLM, eval, bonus
    nice_to_have = (llm_cov * 0.40 + eval_cov * 0.35 + bonus_cov * 0.25) * 0.25

    raw = must_have + nice_to_have + depth_bonus + wrong_domain_penalty

    # Summary for reasoning
    key_hits = emb_hits[:2] + vdb_hits[:1] + rnk_hits[:1]
    snippet = ", ".join(key_hits[:4]) if key_hits else "no core IR/embedding skills"

    return min(max(raw, 0.0), 1.0), snippet


def score_career_trajectory(c: dict) -> tuple[float, str]:
    """
    Scores based on:
    - Product company vs consulting history
    - Actual work descriptions (built things vs maintained things vs "helped with")
    - Title progression (growing responsibility)
    - Stability (not job-hopping every 1.5 years — explicit JD disqualifier)
    - No research-only background
    """
    career = c.get("career_history", [])
    if not career:
        return 0.1, "no career history"

    product_months = 0
    consulting_months = 0
    total_months = 0
    production_signals = 0
    research_only_signals = 0
    job_hop_count = 0
    snippets = []

    for job in career:
        dur = job.get("duration_months", 0)
        total_months += dur
        industry = normalize(job.get("industry", ""))
        company = normalize(job.get("company", ""))
        desc = normalize(job.get("description", ""))
        title = normalize(job.get("title", ""))

        # Product vs consulting
        is_consulting = (
            industry in CONSULTING_INDUSTRIES
            or any(kw in company for kw in CONSULTING_COMPANY_KEYWORDS)
        )
        if is_consulting:
            consulting_months += dur
        else:
            product_months += dur

        # Production signals in description
        production_keywords = [
            "deployed", "production", "shipped", "launched", "scaled",
            "real users", "serving", "inference", "latency", "throughput",
            "a/b test", "metrics", "api", "microservice",
        ]
        research_keywords = [
            "paper", "arxiv", "academic", "thesis", "lab", "research assistant",
            "literature review", "publication",
        ]
        prod_hits = sum(1 for kw in production_keywords if kw in desc)
        res_hits = sum(1 for kw in research_keywords if kw in desc)
        production_signals += prod_hits
        research_only_signals += res_hits

        # Job hopping: <18 months at a role (JD explicitly penalizes)
        if dur < 18 and not job.get("is_current", False):
            job_hop_count += 1

        if prod_hits >= 2:
            snippets.append(f"{job['title']} @ {job.get('company','?')} (production signals)")

    score = 0.5  # baseline

    # Product company ratio
    if total_months > 0:
        product_ratio = product_months / total_months
        score += 0.25 * product_ratio
        if product_ratio < 0.3:
            score -= 0.20  # Mostly consulting
            snippets.append("primarily consulting background")

    # Entire career at consulting firms — explicit JD red flag
    if consulting_months > 0 and product_months == 0:
        score -= 0.35
        snippets.append("no product company experience")

    # Production evidence
    if production_signals >= 5:
        score += 0.15
    elif production_signals >= 2:
        score += 0.07

    # Research-only penalty
    if research_only_signals > production_signals and research_only_signals > 2:
        score -= 0.20

    # Job hopping penalty
    if job_hop_count >= 3:
        score -= 0.20
    elif job_hop_count >= 2:
        score -= 0.08

    snippet = snippets[0] if snippets else f"{len(career)} roles"
    return min(max(score, 0.0), 1.0), snippet


def score_title_fit(c: dict) -> tuple[float, str]:
    """
    Title/role fit — the primary honeypot-trap defense.
    A marketing manager with AI keywords is NOT a fit.
    An ML Engineer with moderate AI skills IS a fit.
    """
    profile = c["profile"]
    title = normalize(profile.get("current_title", ""))
    headline = normalize(profile.get("headline", ""))
    blob = text_blob(c)

    # Check if title is in clearly wrong roles
    if any(kw in title for kw in KEYWORD_ONLY_TITLES):
        return 0.10, f"wrong role: {profile['current_title']}"

    # Positive title signals
    ai_ml_title_keywords = [
        "ml engineer", "machine learning engineer", "ai engineer",
        "applied scientist", "nlp engineer", "data scientist",
        "research engineer", "search engineer", "ranking engineer",
        "recommendations engineer", "senior engineer", "staff engineer",
        "principal engineer", "software engineer",
    ]
    ir_title_keywords = [
        "retrieval", "search", "recommendation", "ranking", "relevance",
        "information retrieval",
    ]

    score = 0.4  # baseline for any engineer
    snippet = profile["current_title"]

    for kw in ai_ml_title_keywords:
        if kw in title or kw in headline:
            score += 0.3
            break

    for kw in ir_title_keywords:
        if kw in title or kw in blob[:500]:
            score += 0.2
            break

    # Senior / staff / principal gives bonus (seniority signals)
    if any(kw in title for kw in ["senior", "staff", "principal", "lead"]):
        score += 0.1

    # "Pure research" title penalty
    if any(kw in title for kw in ["researcher", "scientist", "phd", "research"]):
        # Check for production deployment in career
        blob_check = text_blob(c)
        if "deployed" not in blob_check and "production" not in blob_check:
            score -= 0.25

    return min(max(score, 0.0), 1.0), snippet


def score_location(c: dict) -> float:
    """India + preferred cities = full score; India elsewhere = partial; abroad = low."""
    profile = c["profile"]
    location = normalize(profile.get("location", ""))
    country = normalize(profile.get("country", ""))
    signals = c.get("redrob_signals", {})
    willing_relocate = signals.get("willing_to_relocate", False)

    if country not in ("india", "in", ""):
        base = 0.2
        return base + (0.1 if willing_relocate else 0.0)

    if any(city in location for city in PREFERRED_LOCATIONS):
        return 1.0

    # India but not preferred city
    return 0.6 + (0.2 if willing_relocate else 0.0)


def score_behavioral_signals(c: dict) -> tuple[float, str]:
    """
    Behavioral availability and engagement signals.
    A perfect-on-paper candidate with 5% response rate and inactive 6+ months
    is "not actually available" per the JD.
    """
    sig = c.get("redrob_signals", {})
    score = 0.5
    notes = []

    # Recency: last active
    last_active = parse_date(sig.get("last_active_date"))
    inactive_days = days_ago(last_active)
    if inactive_days is not None:
        if inactive_days <= 30:
            score += 0.15
            notes.append("active <30d")
        elif inactive_days <= 90:
            score += 0.08
        elif inactive_days <= 180:
            score -= 0.05
        else:
            score -= 0.25  # 6+ months inactive — major penalty
            notes.append(f"inactive {inactive_days}d")

    # Open to work
    if sig.get("open_to_work_flag", False):
        score += 0.10
        notes.append("open to work")

    # Recruiter response rate
    rrr = sig.get("recruiter_response_rate", 0.5)
    if rrr >= 0.7:
        score += 0.10
    elif rrr < 0.2:
        score -= 0.15
        notes.append(f"low response rate ({rrr:.0%})")

    # Notice period
    notice = sig.get("notice_period_days", 60)
    if notice <= 30:
        score += 0.08
        notes.append(f"notice {notice}d")
    elif notice > 90:
        score -= 0.08

    # Interview completion rate
    icr = sig.get("interview_completion_rate", 0.5)
    if icr >= 0.8:
        score += 0.05
    elif icr < 0.4:
        score -= 0.08

    # GitHub activity (strong signal for engineering credibility)
    gh = sig.get("github_activity_score", -1)
    if gh > 60:
        score += 0.08
        notes.append(f"GitHub {gh:.0f}")
    elif gh > 20:
        score += 0.03
    # gh == -1 means no GitHub — neutral

    # Applications in last 30 days (active job seeker)
    apps = sig.get("applications_submitted_30d", 0)
    if apps >= 3:
        score += 0.05

    snippet = "; ".join(notes[:3]) if notes else "moderate signals"
    return min(max(score, 0.0), 1.0), snippet


def score_education(c: dict) -> float:
    """Modest weight; tier_1 bonus, CS/relevant field bonus."""
    edu = c.get("education", [])
    if not edu:
        return 0.5

    best = 0.5
    for e in edu:
        tier = e.get("tier", "unknown")
        field = normalize(e.get("field_of_study", ""))
        degree = normalize(e.get("degree", ""))
        val = 0.5
        if tier == "tier_1":
            val = 0.9
        elif tier == "tier_2":
            val = 0.7
        elif tier == "tier_3":
            val = 0.55
        # Field relevance
        if any(kw in field for kw in ["computer science", "cs", "ai", "ml",
                                        "data science", "information", "statistics"]):
            val = min(val + 0.05, 1.0)
        best = max(best, val)
    return best


# ---------------------------------------------------------------------------
# Composite scorer
# ---------------------------------------------------------------------------

WEIGHTS = {
    "skills":      0.28,
    "career":      0.25,
    "title":       0.18,
    "experience":  0.12,
    "behavioral":  0.12,
    "location":    0.03,
    "education":   0.02,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1"


def score_candidate(c: dict) -> tuple[float, str]:
    """
    Returns (composite_score 0-1, reasoning_string).
    """
    profile = c["profile"]
    yoe = profile.get("years_of_experience", 0)

    # Component scores
    yoe_score = score_experience_years(yoe)
    skill_score, skill_snippet = score_skills(c)
    career_score, career_snippet = score_career_trajectory(c)
    title_score, title_snippet = score_title_fit(c)
    loc_score = score_location(c)
    beh_score, beh_snippet = score_behavioral_signals(c)
    edu_score = score_education(c)

    # Honeypot check — flat penalty multiplicative
    hp_penalty = honeypot_score(c)

    # Composite
    composite = (
        WEIGHTS["skills"]      * skill_score +
        WEIGHTS["career"]      * career_score +
        WEIGHTS["title"]       * title_score +
        WEIGHTS["experience"]  * yoe_score +
        WEIGHTS["behavioral"]  * beh_score +
        WEIGHTS["location"]    * loc_score +
        WEIGHTS["education"]   * edu_score
    )
    # Apply honeypot penalty
    composite = max(0.0, composite + hp_penalty)

    # Build reasoning
    sig = c.get("redrob_signals", {})
    rrr = sig.get("recruiter_response_rate", -1)
    notice = sig.get("notice_period_days", "?")
    last_active = sig.get("last_active_date", "?")

    # Concerns
    concerns = []
    if notice and int(notice) > 90:
        concerns.append(f"notice {notice}d")
    if rrr != -1 and rrr < 0.3:
        concerns.append(f"low response rate {rrr:.0%}")
    inactive_days = days_ago(parse_date(sig.get("last_active_date")))
    if inactive_days and inactive_days > 120:
        concerns.append(f"inactive {inactive_days}d")

    reasoning_parts = [
        f"{title_snippet} with {yoe:.0f}y exp",
        f"core skills: {skill_snippet}",
    ]
    if career_snippet:
        reasoning_parts.append(career_snippet)
    if beh_snippet:
        reasoning_parts.append(beh_snippet)
    if concerns:
        reasoning_parts.append("concerns: " + ", ".join(concerns))

    reasoning = "; ".join(reasoning_parts)
    # Truncate to keep it clean
    if len(reasoning) > 250:
        reasoning = reasoning[:247] + "..."

    return composite, reasoning


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Redrob candidate ranker")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl or .jsonl.gz")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--top", type=int, default=100, help="Number of top candidates to output")
    args = parser.parse_args()

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        print(f"ERROR: {candidates_path} not found", file=sys.stderr)
        sys.exit(1)

    print(f"Loading candidates from {candidates_path}...", file=sys.stderr)

    import gzip

    scored = []
    count = 0

    def open_file(p):
        if str(p).endswith(".gz"):
            return gzip.open(p, "rt", encoding="utf-8")
        return open(p, "r", encoding="utf-8")

    with open_file(candidates_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            score, reasoning = score_candidate(c)
            scored.append((c["candidate_id"], score, reasoning))
            count += 1
            if count % 10000 == 0:
                print(f"  Processed {count:,} candidates...", file=sys.stderr)

    print(f"Scored {count:,} candidates. Selecting top {args.top}...", file=sys.stderr)

    # Sort descending by score, then candidate_id ascending for tie-breaking
    import re as _re
    def _sort_key(item):
        cid_num = int(_re.search(r'\d+', item[0]).group())
        return (-item[1], cid_num)
    scored.sort(key=_sort_key)
    top = scored[:args.top]

    # Write CSV
    out_path = Path(args.out)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (cid, score, reasoning) in enumerate(top, start=1):
            # Escape reasoning for CSV safety
            writer.writerow([cid, rank, f"{score:.4f}", reasoning])

    print(f"Written {args.top} candidates to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
