# Redrob Hackathon — Intelligent Candidate Ranking System

A multi-signal hybrid candidate ranker that scores candidates the way a great recruiter would: by understanding career substance, not just keyword overlap.

## Quickstart

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

That single command produces the submission CSV from the raw candidates file.

## Architecture

### Design principle: understand, don't match

The JD explicitly warns that keyword matching is a trap. This system doesn't look for the word "Pinecone" in a skills list — it looks for evidence that a candidate has done embedding-based retrieval work in production across their entire career history.

### Scoring components (7 signals, weighted)

| Component | Weight | What it measures |
|-----------|--------|-----------------|
| Skills coverage | 28% | Semantic coverage across 6 must-have categories (embeddings, vector DBs, ranking/retrieval, Python, LLMs, eval frameworks). Depth-weighted by proficiency + duration_months. |
| Career trajectory | 25% | Product company vs consulting ratio, production deployment signals in job descriptions, job-hopping penalty, research-only penalty. |
| Title/role fit | 18% | Primary honeypot defense — filters out "Marketing Manager with AI skills" profiles. |
| Experience years | 12% | Peaks at JD sweet-spot (6-8y), degrades gracefully outside 5-9y. |
| Behavioral signals | 12% | Availability multiplier: last_active_date, open_to_work, recruiter_response_rate, notice_period, interview_completion_rate, GitHub activity. |
| Location | 3% | India + preferred cities (Noida, Pune, Hyderabad, Mumbai, Delhi-NCR) = full score; abroad = low. |
| Education | 2% | Tier-1 bonus, CS/relevant field bonus; low weight since JD deprioritizes it. |

### Honeypot detection

Four cross-validation checks run on every candidate:
1. **Expert proficiency with 0 duration_months** → impossible, -0.30 penalty
2. **10+ expert skills** → statistically implausible, -0.25 penalty  
3. **Claimed YoE > career timeline + 3y** → inconsistent dates, -0.35 penalty
4. **Sum of duration_months < 40% of claimed YoE in months** → sparse history vs bold claims, -0.20 penalty

Honeypots accumulate penalties multiplicatively and naturally fall below the top-100 threshold.

### Keyword-trap defense

The skills scorer uses **category coverage** (embedding models, vector databases, retrieval/ranking, Python ecosystem) not individual keyword lookup. A candidate who describes "built a two-stage dense retrieval pipeline" in their job description gets credit for embedding and retrieval signals even if they don't list "Sentence Transformers" as a skill. Coverage is computed against free-text across the entire profile.

### Behavioral down-weighting

The JD explicitly says a candidate inactive for 6+ months with 5% response rate is "not actually available." The behavioral scorer applies:
- −0.25 for last_active > 180 days ago
- −0.15 for recruiter_response_rate < 0.20
- −0.08 for notice_period > 90 days
- +0.15 for active within 30 days + open_to_work + good GitHub score

### Consulting-firm filter

Explicit JD disqualifier: candidates whose entire career is at consulting/IT-services companies (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini, etc.) with zero product-company experience receive a −0.35 career penalty.

## Performance

- **Runtime**: ~60 seconds for 100,000 candidates on a single CPU core
- **Memory**: ~2 GB peak (one candidate loaded at a time from JSONL stream)
- **No GPU, no network, no external API calls**

Well within the 5-minute / 16GB / CPU-only constraints.

## Files

```
rank.py                      # Main ranker — produces submission.csv
requirements.txt             # Python dependencies (just stdlib + built-ins)
submission.csv               # Output: top-100 ranked candidates
submission_metadata.yaml     # Portal metadata template
README.md                    # This file
```

## Dependencies

Only Python standard library (json, csv, datetime, argparse, re, gzip). No pip installs required. requirements.txt is included for completeness.

## Reproducing the submission

```bash
# From repo root, with candidates.jsonl in the same directory:
python rank.py --candidates ./candidates.jsonl --out ./submission.csv

# Or with gzipped file:
python rank.py --candidates ./candidates.jsonl.gz --out ./submission.csv
```

Output is validated with the provided `validate_submission.py`:
```bash
python validate_submission.py submission.csv
# → Submission is valid.
```
