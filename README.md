# Intelligent Candidate Discovery & Ranking System

![Redrob AI Hackathon 2025](https://img.shields.io/badge/Redrob%20AI-Hackathon%202025-blue)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green)
![CPU Only](https://img.shields.io/badge/Inference-CPU%20Only-orange)

A hybrid candidate ranking pipeline that combines **semantic embeddings**, **74 engineered features**, **behavioral signals**, and a **multiplicative penalty system** to surface the top 100 most relevant candidates for ML/AI engineering roles — in **under 5 seconds** on 100K profiles.

---

## Architecture Overview

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│                          5-STAGE HYBRID RANKING PIPELINE                          │
├──────────────┬──────────────┬────────────────┬─────────────────┬──────────────────┤
│   STAGE 1    │   STAGE 2    │    STAGE 3     │    STAGE 4      │    STAGE 5       │
│   Semantic   │  Structured  │   Behavioral   │   Penalties     │    Reasoning     │
│  Similarity  │   Scoring    │    Scoring     │   & Filters     │   Generation     │
│   (35%)      │    (50%)     │     (15%)      │  (Multiplier)   │   (Rule-based)   │
├──────────────┼──────────────┼────────────────┼─────────────────┼──────────────────┤
│ all-MiniLM   │ 74 features  │ Response rate  │ Keyword stuffer │ JD-specific      │
│ cosine sim   │ across 6     │ Notice period  │ -> 0.15x        │ reasoning with   │
│ vs JD        │ dimensions   │ Open to work   │ Consulting-only │ signal citations │
│ embeddings   │              │ GitHub activity│ -> 0.30x        │ & honest         │
│              │              │ Interview rate │ Non-tech title  │ concerns         │
│              │              │ Profile quality│ -> 0.10x        │                  │
│              │              │                │ Honeypot        │                  │
│              │              │                │ -> 0.01x        │                  │
└──────────────┴──────────────┴────────────────┴─────────────────┴──────────────────┘
```

---

## Benchmark Results (Full 100K Dataset)

### Pipeline Performance

| Metric | Value |
|--------|-------|
| Pre-computation (offline, one-time) | **~4.5 min** |
| Ranking (online, 100K candidates) | **~4.1 seconds** |
| Memory usage (artifacts) | ~541 MB |
| Compute | **CPU only, no GPU** |
| Network | **Not required** |
| Constraints compliance | **✓ All met** |

### Top 100 Quality

| Check | Result |
|-------|--------|
| **ML/AI Titles only** | **100%** — all genuine AI/ML engineers |
| **Keyword stuffers** | **0%** — no fake AI skills on non-ML profiles |
| **Non-tech titles** | **0%** — no HR Managers, Graphic Designers, etc. |
| **Consulting-only** | **0%** — no pure TCS/Infosys/Wipro careers |
| **Honeypots** | **0%** (DQ threshold: >10%) |
| **India-based** | **98%** |
| **5-9 year experience band** | **85%** |
| **Response rate > 0.5** | **77%** |
| **Open to work** | **88%** |
| **GitHub activity > 0** | **83%** |

### Full Dataset Trap Detection

| Pattern | Count | % of 100K |
|---------|-------|-----------|
| Non-tech title flagged | 68,821 | 68.8% |
| Consulting-only | 10,822 | 10.8% |
| Keyword stuffers (non-tech + AI skills) | 5,712 | 5.7% |
| Generic summary templates | 5,517 | 5.5% |
| Honeypots detected | 5,364 | 5.4% |
| Timeline inconsistencies | 47 | <0.1% |

### Top 10 Candidates

| Rank | Candidate ID | Title | Score |
|------|--------------|-------|-------|
| 1 | CAND_0046525 | Senior Machine Learning Engineer | 0.9576 |
| 2 | CAND_0077337 | Staff Machine Learning Engineer | 0.9235 |
| 3 | CAND_0062247 | AI Engineer | 0.9234 |
| 4 | CAND_0050454 | AI Engineer | 0.9231 |
| 5 | CAND_0018499 | Senior Machine Learning Engineer | 0.9209 |
| 6 | CAND_0098846 | AI Engineer | 0.9194 |
| 7 | CAND_0081846 | Lead AI Engineer | 0.9154 |
| 8 | CAND_0039383 | Applied ML Engineer | 0.9115 |
| 9 | CAND_0002025 | Senior AI Engineer | 0.9094 |
| 10 | CAND_0071974 | Senior AI Engineer | 0.9081 |

---

## Setup

```bash
# Clone and enter directory
cd redrob-candidate-ranker

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Prerequisites

- Python 3.10+
- 8+ GB RAM recommended
- No GPU required (all inference runs on CPU)

---

## Usage

```bash
# Step 1: Pre-compute embeddings & features (offline, ~5 min)
python precompute.py --candidates candidates.jsonl --out artifacts/

# Step 2: Rank candidates (online, <5 sec)
python rank.py --candidates candidates.jsonl --artifacts artifacts/ --out submission.csv

# Step 3: Validate format
python validate_submission.py submission.csv

# Step 4: Interactive sandbox
streamlit run app.py
```

---

## File Structure

```
.
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── submission_metadata.yaml     # Team & methodology metadata
├── rank.py                      # 5-stage ranking pipeline (678 lines)
├── precompute.py                # Embedding generation + 74 features (901 lines)
├── app.py                       # Streamlit sandbox (655 lines)
├── submission.csv               # Ranked top-100 output
├── presentation.pdf             # Hackathon deck
├── presentation.html            # Deck source
├── validate_submission.py       # Format validator
├── artifacts/                   # Pre-computed embeddings & features
│   ├── candidate_embeddings.npy # 100K x 384 float32
│   ├── candidate_features.pkl  # 74 features per candidate
│   ├── candidate_ids.pkl
│   ├── candidate_metadata.pkl
│   ├── jd_embedding.npy
│   └── jd_features.pkl
└── data/                        # Challenge data
    └── [PUB] India_runs_data_and_ai_challenge/
```

---

## Feature Engineering (74 Features)

| Dimension | Features | Weight |
|-----------|----------|--------|
| **Title Tier** | ML/AI title classification, Data title, SW title, Non-tech flag, keyword-in-title detection | 30% of structured |
| **Career Substance** | ML role ratio, product vs consulting months, production/ranking/retrieval/LLM deployment signals | 35% |
| **Skills Relevance** | Core AI skills count, supporting skills count, endorsement depth, avg duration, keyword stuffing detection | 15% |
| **Experience** | 5-9 yr sweet spot scoring, flexible band scaling | 8% |
| **Location** | Preferred (Pune/Noida) → 1.0, Viable Indian cities → 0.7, India → 0.4, international → 0.1 | 5% |
| **Education** | Top-tier institution, CS/ML degree, tier-2 institution | 7% |
| **Behavioral** | Response rate, notice period fit, open-to-work, GitHub activity, interview completion, profile completeness, verified contact | 15% (separate stage) |

### Scoring Formula

```
Final Score = (0.35 × Semantic + 0.50 × Structured + 0.15 × Behavioral) × ∏ Penalties
```

**Penalty Multipliers:**
- **0.15x** — Keyword stuffer (non-tech title + 3+ AI core skills)
- **0.10x** — Non-tech title with zero ML career signals
- **0.30x** — Consulting-only career (80%+ at TCS/Infosys/Wipro, no product experience)
- **0.50x** — Generic summary template ("driving outcomes in my domain")
- **0.50x** — Timeline inconsistency (stated vs computed experience gap)
- **0.30x** — Foreign country, not willing to relocate
- **0.01x** — Honeypot (keyword stuffer + generic summary + non-tech = multi-flag match)

---

## Key Design Decisions

1. **Semantic embeddings + structured features** — Not either/or. Embeddings catch fuzzy semantics ("built recommendation systems" without using "ML" in title); structured features catch what embeddings miss (keyword stuffing, consulting-only careers).

2. **Multiplicative penalties** — Penalties compound correctly. A keyword stuffer who's also consulting-only gets `0.15 × 0.30 = 0.045x`, not `0.15 + 0.30 = 0.45x`. This crushes truly bad candidates while letting borderline cases compete on merit.

3. **Intent understanding over keyword matching** — The JD says "scrappy product-engineering attitude" — that's not a keyword. Our system infers it from career patterns: product-company ratio, production deployment signals, ranking/retrieval experience in career descriptions.

4. **Explainable outputs** — Every candidate gets rule-based reasoning citing specific signals. No black box — a recruiter can read "Ranking systems + production ML deployment + deep AI/ML focus" and understand the ranking.

5. **Efficient pre-computation** — 5-minute offline step generates all embeddings + features. The online ranker loads artifacts and scores 100K candidates in ~4 seconds, well within the 5-minute constraint.

---

## License

MIT
