# Redrob Hackathon — Intelligent Candidate Discovery & Ranking

Ranks the top 100 candidates from a 100,000-candidate pool for Redrob's
**Senior AI Engineer, Founding Team** role.

## TL;DR — reproduce the submission

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

Runtime on a 16GB CPU-only laptop: **~65 seconds** for the full 100K pool
(well inside the 5-minute / 16GB / CPU-only / no-network budget). No GPU,
no API calls, no precomputation step required — it's a single command.

## The problem with naive approaches

The job description explicitly warns: *"the right answer is not 'find
candidates whose skills section contains the most AI keywords.'"* A pure
embedding-similarity ranker falls straight into this trap — it will rank an
HR Manager who lists nine AI buzzwords above a backend engineer who actually
built a recommendation system but never says "RAG" or "Pinecone." The
provided `sample_submission.csv` demonstrates exactly this failure mode:
its top picks are HR Managers, Content Writers, and Graphic Designers.

So this isn't purely a semantic search problem — it's a **structured
requirement-matching problem with a semantic layer on top**, plus a
behavioral-availability layer, plus an honeypot filter.

## Architecture

```
candidates.jsonl (100K)
        │
        ▼
┌───────────────────┐
│ Feature extraction │  one pass, per candidate:
│  (rank.py)         │   - text blob (headline+summary+career+skills)
└─────────┬──────────┘   - structured requirement hits (jd_requirements.py)
          │               - honeypot suspicion heuristics
          │               - behavioral signal aggregate
          │               - location/notice/seniority preference fit
          ▼
┌───────────────────┐
│ TF-IDF + cosine    │  candidate text vs. a hand-written dense JD anchor
│ similarity          │  (bigrams, sublinear TF, English stopwords)
└─────────┬──────────┘
          ▼
┌───────────────────────────────────────────┐
│ Composite score =                          │
│   0.45 × semantic_similarity               │
│ + 0.30 × structured_must_have_match        │
│ + 0.15 × behavioral_signal_score           │
│ + 0.10 × preference_alignment              │
│ + 0.05 × nice_to_have_bonus                │
│ × (1 − 0.6 × disqualifier_penalty)         │
│ × (0.05 if honeypot_suspect else 1)        │
└─────────┬───────────────────────────────────┘
          ▼
   Sort, dedupe ties (candidate_id ascending),
   take top 100, write submission.csv
```

### Why TF-IDF instead of a neural embedding model?

The compute constraints are **CPU-only, no network, 5-minute wall clock**.
A `sentence-transformers` model is the better embedding choice in
production (and the code is structured so it's a drop-in swap — see
`rank.py`'s `semantic_scores()` function), but this hackathon sandbox has
no route to HuggingFace's model hub, so we couldn't safely depend on a
network download at ranking time without risking Stage 3 reproduction
failure on a grader's machine with different network policy. TF-IDF +
cosine similarity is fully self-contained, deterministic, and fast at
100K scale (~30s), and — combined with the structured requirement layer
below — it doesn't need to do the semantic heavy lifting alone.

**If you want to upgrade to neural embeddings on your own machine:** install
`sentence-transformers`, run a one-time `model = SentenceTransformer(...)`
to populate the local cache (this happens *before* ranking, with network
on, which the spec explicitly allows — see README.md's note on
pre-computation), then swap `semantic_scores()` to embed with that model
instead of TF-IDF. The rest of the pipeline (structured matching, honeypot
filter, behavioral scoring) doesn't change.

### Structured requirement matching (`jd_requirements.py`)

The JD has four explicit hard "must-have" capability areas (embeddings/
retrieval, vector-DB/hybrid-search, Python, evaluation frameworks) and an
explicit list of *disqualifying* patterns the company says they actively
reject: pure-research-only careers, LangChain-tutorial-only AI exposure,
senior titles with no recent hands-on coding, job-hoppers, all-consulting
careers (TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini), and CV/speech/
robotics specialists without NLP/IR crossover. These are hand-encoded as
keyword/structure rules in `jd_requirements.py` and applied as a *soft*
multiplicative penalty (`disqualifier_penalty`), not a hard filter — so a
borderline case isn't silently deleted, just pushed down.

### Honeypot detection

The README warns of ~80 honeypot candidates with "subtly impossible
profiles." We don't have access to the ground truth, so detection is
heuristic, based on internal consistency checks within a candidate's own
record:

- Sum of `career_history[].duration_months` is wildly inconsistent with
  stated `years_of_experience` (ratio outside roughly 0.4–2.2×).
- A skill is marked `expert`/`advanced` proficiency but
  `duration_months ≤ 2` — i.e., claimed mastery with effectively no time
  spent.
- 8+ skills marked `expert` (unrealistic breadth at "expert" level).
- Stated experience exceeds the time since the candidate's earliest
  recorded career-history start date by more than 1.5 years.

Two or more of these trigger `is_honeypot_suspect`, which multiplies the
candidate's score by 0.05 (pushed to the bottom, not deleted, in case the
heuristic has false positives). On the full 100K pool this flags 22
candidates; none land in the top 100 (their post-penalty scores are
~0.015–0.045, versus a ~0.68 minimum score in our actual top 100).

### Behavioral signals

Per `redrob_signals_doc.md`, a perfect-on-paper candidate who's inactive or
unresponsive isn't actually hireable. We aggregate seven signals into a
single 0–1 behavioral score: recency of `last_active_date`,
`open_to_work_flag`, `recruiter_response_rate`, `interview_completion_rate`,
`offer_acceptance_rate` (neutral-imputed at 0.5 when no prior offer
history, i.e. `-1`), `profile_completeness_score`, and
`github_activity_score` (neutral-imputed when `-1`/no GitHub linked, since
absence of a GitHub link isn't itself disqualifying for this role).

### Preference alignment

Location (Pune/Noida preferred, Hyderabad/Mumbai/Delhi-NCR welcome per the
JD, India generally favorable, international only if willing to relocate
since Redrob doesn't sponsor visas), notice period (≤30 days ideal per the
JD), and experience-band fit (5–9 years ideal, softer band 3–15 years,
outside that treated cautiously) are combined into a preference score.

### Reasoning generation

No LLM calls are used to generate the `reasoning` column — every clause is
assembled directly from the candidate's own extracted fields (title,
company, years of experience, which JD requirement areas they actually
hit, top skills, location, notice period, and any concerns like low
response rate or not being open-to-work). This guarantees the reasoning
can't hallucinate a skill or employer that isn't in the candidate's
profile, and naturally varies between candidates since it's driven by
their actual data, not a template with name-substitution.

## Files

| File | Purpose |
|---|---|
| `rank.py` | Main pipeline: load → extract features → score → rank → write CSV |
| `jd_requirements.py` | Hand-encoded structured representation of the JD's hard requirements, disqualifiers, and preferences |
| `requirements.txt` | Python dependencies (numpy, pandas, scikit-learn — no GPU libs) |
| `submission_metadata.yaml` | Team/contact/declaration metadata for the portal |
| `submission.csv` | The actual top-100 ranking submitted |

## AI tools used

Claude was used throughout development: drafting the initial architecture,
writing/iterating on `rank.py` and `jd_requirements.py`, and debugging the
tie-breaking logic against the official `validate_submission.py`. All
JD-requirement encoding, scoring-weight decisions, and honeypot-heuristic
design were reviewed and tuned against the actual dataset output by a
human before submission, per the spec's AI-tools declaration guidance.

## Reproducing on a fresh machine

```bash
git clone <this-repo>
cd <this-repo>
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv   # confirms format validity
```
