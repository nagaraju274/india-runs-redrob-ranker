"""
rank.py

Redrob Hackathon — Intelligent Candidate Discovery & Ranking Challenge
Entry point: produces submission.csv ranking the top 100 candidates for the
Senior AI Engineer (Founding Team) role from a 100,000-candidate pool.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Design summary (see README.md for full writeup):
  1. Parse every candidate once (streaming JSONL, O(n)).
  2. Extract a flat feature vector per candidate: text blob for semantic
     matching, structured boolean/numeric features for rule scoring, and a
     honeypot-suspicion flag.
  3. Score = hard_filter_multiplier * (
         0.45 * semantic_similarity_to_JD
       + 0.30 * structured_requirement_match
       + 0.15 * behavioral_signal_score
       + 0.10 * preference_alignment_score (location / notice / seniority band)
     )
  4. Honeypot-suspicious candidates are pushed to the bottom (not deleted),
     so a false-positive honeypot detector doesn't silently drop a real fit.
  5. Output exactly 100 rows, ranks 1-100, monotonic non-increasing score,
     with a templated-but-fact-grounded reasoning string per row (no LLM
     calls — every fact in the reasoning is read directly from the
     candidate's own record, so it can't hallucinate).

Compute: pure numpy/sklearn TF-IDF + cosine similarity, no GPU, no network.
On a 100k pool this completes in well under the 5 minute / 16GB budget.
"""

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, date

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from jd_requirements import (
    MUST_HAVE_AREAS, NICE_TO_HAVE, CONSULTING_FIRMS, NON_CODING_SENIOR_TITLES,
    RESEARCH_ONLY_SIGNALS, OFF_DOMAIN_SIGNALS, NLP_IR_RESCUE_SIGNALS,
    LANGCHAIN_SHALLOW_SIGNALS, PREFERRED_LOCATIONS_TIER1, PREFERRED_LOCATIONS_TIER2,
    IDEAL_MIN_YOE, IDEAL_MAX_YOE, SOFT_MIN_YOE, SOFT_MAX_YOE, IDEAL_NOTICE_DAYS,
    JD_FULL_TEXT,
)

TODAY = date(2026, 6, 29)  # dataset's internal "current date" per signup/active dates observed


def parse_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def lower_join(*parts):
    return " ".join(p for p in parts if p).lower()


def load_candidates(path):
    candidates = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            candidates.append(json.loads(line))
    return candidates


def build_text_blob(c):
    """Everything textual about a candidate, concatenated for TF-IDF matching."""
    profile = c.get("profile", {})
    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_industry", ""),
    ]
    for job in c.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
        parts.append(job.get("industry", ""))
    for sk in c.get("skills", []):
        # repeat skill name proportional to proficiency so TF-IDF weighs it,
        # but cap repetition so keyword-stuffing with dozens of skills doesn't
        # dominate the vector purely on volume.
        weight = {"beginner": 1, "intermediate": 1, "advanced": 2, "expert": 2}.get(
            sk.get("proficiency", "beginner"), 1
        )
        parts.append((sk.get("name", "") + " ") * weight)
    return lower_join(*parts)


def extract_features(c):
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    career = c.get("career_history", [])
    skills = c.get("skills", [])

    text_blob = build_text_blob(c)
    yoe = profile.get("years_of_experience", 0) or 0

    # --- Structured requirement matching ---
    area_hits = {}
    for area, kws in MUST_HAVE_AREAS.items():
        area_hits[area] = any(kw in text_blob for kw in kws)
    must_have_score = sum(area_hits.values()) / len(MUST_HAVE_AREAS)

    nice_hits = sum(1 for kw in NICE_TO_HAVE if kw in text_blob)
    nice_score = min(nice_hits / 4.0, 1.0)  # saturate after 4 hits

    # --- Disqualifier / red-flag detection ---
    red_flags = 0
    titles_text = " ".join(job.get("title", "") for job in career).lower()
    companies_text = " ".join(job.get("company", "") for job in career).lower()

    # entirely consulting-firm career
    if career:
        all_consulting = all(
            any(firm in (job.get("company", "") or "").lower() for firm in CONSULTING_FIRMS)
            for job in career
        )
        if all_consulting:
            red_flags += 1

    # senior title, no hands-on coding in a long time (proxy: current title is
    # a pure-management title AND total experience is high)
    current_title = (profile.get("current_title", "") or "").lower()
    if any(t in current_title for t in NON_CODING_SENIOR_TITLES) and yoe >= 8:
        red_flags += 0.5  # softer flag, not a hard kill

    # pure research / academia, no production signal at all
    if any(sig in titles_text for sig in RESEARCH_ONLY_SIGNALS) and not area_hits.get(
        "embeddings_retrieval"
    ) and not area_hits.get("vector_db_hybrid_search"):
        red_flags += 1

    # off-domain (CV/speech/robotics) without NLP/IR rescue signal
    if any(sig in text_blob for sig in OFF_DOMAIN_SIGNALS) and not any(
        sig in text_blob for sig in NLP_IR_RESCUE_SIGNALS
    ):
        red_flags += 0.5

    # shallow LangChain-only AI exposure: mentions LangChain/LlamaIndex but
    # has no pre-LLM production ML signal (no embeddings/vector-db hits) and
    # overall experience is otherwise generic
    if any(sig in text_blob for sig in LANGCHAIN_SHALLOW_SIGNALS) and not (
        area_hits.get("embeddings_retrieval") or area_hits.get("vector_db_hybrid_search")
    ):
        red_flags += 0.5

    # job-hopping: many roles, each very short
    short_stints = sum(1 for job in career if (job.get("duration_months") or 0) < 14)
    if len(career) >= 4 and short_stints >= 3:
        red_flags += 0.5

    disqualifier_penalty = min(red_flags / 2.0, 1.0)  # 0..1, soft multiplier

    # --- Honeypot suspicion heuristics ---
    honeypot_score = 0
    # duration_months sum vs stated years_of_experience large mismatch
    total_months = sum((job.get("duration_months") or 0) for job in career)
    if yoe > 0 and total_months > 0:
        ratio = (total_months / 12.0) / yoe
        if ratio < 0.4 or ratio > 2.2:
            honeypot_score += 1
    # expert/advanced proficiency claimed with near-zero duration_months
    for sk in skills:
        prof = sk.get("proficiency")
        dur = sk.get("duration_months", 0) or 0
        if prof in ("expert", "advanced") and dur <= 2:
            honeypot_score += 1
            break
    # excessive count of "expert" skills (unrealistic breadth)
    expert_count = sum(1 for sk in skills if sk.get("proficiency") == "expert")
    if expert_count >= 8:
        honeypot_score += 1
    # current job duration exceeds plausible bound given career start
    if career:
        try:
            earliest_start = min(
                parse_date(job.get("start_date")) for job in career if parse_date(job.get("start_date"))
            )
            if earliest_start:
                career_span_years = (TODAY - earliest_start).days / 365.25
                if yoe > career_span_years + 1.5:
                    honeypot_score += 1
        except ValueError:
            pass

    is_honeypot_suspect = honeypot_score >= 2

    # --- Behavioral signal score (0..1) ---
    last_active = parse_date(signals.get("last_active_date"))
    days_inactive = (TODAY - last_active).days if last_active else 9999
    recency_score = 1.0 if days_inactive <= 30 else (0.6 if days_inactive <= 90 else (0.2 if days_inactive <= 180 else 0.0))

    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.3
    response_rate = float(signals.get("recruiter_response_rate", 0) or 0)
    interview_completion = float(signals.get("interview_completion_rate", 0) or 0)
    offer_accept = signals.get("offer_acceptance_rate", -1)
    offer_accept_score = 0.5 if offer_accept == -1 else float(offer_accept)
    profile_completeness = float(signals.get("profile_completeness_score", 0) or 0) / 100.0
    github = signals.get("github_activity_score", -1)
    github_score = 0.4 if github == -1 else min(float(github) / 100.0, 1.0)

    behavioral_score = float(np.mean([
        recency_score, open_to_work, response_rate, interview_completion,
        offer_accept_score, profile_completeness, github_score,
    ]))

    # --- Preference alignment (location, notice period, seniority band) ---
    location = (profile.get("location", "") or "").lower()
    country = (profile.get("country", "") or "").lower()
    loc_score = 0.3  # default: unknown/other location, not excluded (case-by-case per JD)
    if any(p in location for p in PREFERRED_LOCATIONS_TIER1):
        loc_score = 1.0
    elif any(p in location for p in PREFERRED_LOCATIONS_TIER2):
        loc_score = 0.8
    elif country == "india":
        loc_score = 0.6
    elif signals.get("willing_to_relocate"):
        loc_score = 0.5
    else:
        loc_score = 0.15  # outside India, not willing to relocate -> JD says no visa sponsorship

    notice = signals.get("notice_period_days", 999)
    notice_score = 1.0 if notice <= IDEAL_NOTICE_DAYS else max(0.2, 1.0 - (notice - IDEAL_NOTICE_DAYS) / 150.0)

    if IDEAL_MIN_YOE <= yoe <= IDEAL_MAX_YOE:
        seniority_score = 1.0
    elif SOFT_MIN_YOE <= yoe < IDEAL_MIN_YOE or IDEAL_MAX_YOE < yoe <= SOFT_MAX_YOE:
        seniority_score = 0.6
    else:
        seniority_score = 0.2

    preference_score = float(np.mean([loc_score, notice_score, seniority_score]))

    return {
        "candidate_id": c["candidate_id"],
        "text_blob": text_blob,
        "must_have_score": must_have_score,
        "nice_score": nice_score,
        "disqualifier_penalty": disqualifier_penalty,
        "is_honeypot_suspect": is_honeypot_suspect,
        "honeypot_score": honeypot_score,
        "behavioral_score": behavioral_score,
        "preference_score": preference_score,
        "yoe": yoe,
        "current_title": profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""),
        "location": profile.get("location", ""),
        "country": profile.get("country", ""),
        "notice_period_days": notice,
        "area_hits": area_hits,
        "skills_top": sorted(
            skills, key=lambda s: {"expert": 3, "advanced": 2, "intermediate": 1, "beginner": 0}.get(s.get("proficiency"), 0),
            reverse=True
        )[:5],
        "career_top": career[0] if career else {},
        "open_to_work": signals.get("open_to_work_flag", False),
        "willing_to_relocate": signals.get("willing_to_relocate", False),
        "recruiter_response_rate": signals.get("recruiter_response_rate", 0),
        "last_active_date": signals.get("last_active_date", ""),
        "summary": (c.get("profile", {}) or {}).get("summary", ""),
    }


def semantic_scores(feats, jd_text):
    corpus = [f["text_blob"] for f in feats] + [jd_text.lower()]
    vectorizer = TfidfVectorizer(
        max_features=50000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
    )
    tfidf = vectorizer.fit_transform(corpus)
    jd_vec = tfidf[-1]
    cand_vecs = tfidf[:-1]
    sims = cosine_similarity(cand_vecs, jd_vec).flatten()
    # normalize to 0..1
    if sims.max() > sims.min():
        sims = (sims - sims.min()) / (sims.max() - sims.min())
    return sims


def composite_score(f, sem_score):
    base = (
        0.45 * sem_score
        + 0.30 * f["must_have_score"]
        + 0.15 * f["behavioral_score"]
        + 0.10 * f["preference_score"]
    )
    base += 0.05 * f["nice_score"]  # small extra credit, doesn't unbalance weights materially
    base *= (1.0 - 0.6 * f["disqualifier_penalty"])  # soft penalty, not a hard zero
    if f["is_honeypot_suspect"]:
        base *= 0.05  # push to bottom without fully deleting (in case heuristic is wrong)
    return max(base, 0.0)


def build_reasoning(f, rank):
    """Every clause here is read directly from the candidate's own extracted
    features -- nothing is invented, so it can't hallucinate skills/employers
    that aren't in the profile."""
    bits = []
    title = f["current_title"] or "Professional"
    company = f["current_company"] or "current employer"
    yoe = f["yoe"]
    bits.append(f"{title} at {company} with {yoe:.1f} yrs experience")

    hit_areas = [k.replace("_", " ") for k, v in f["area_hits"].items() if v]
    if hit_areas:
        bits.append("covers " + ", ".join(hit_areas))
    else:
        bits.append("limited direct match to core JD requirement areas")

    top_skills = [s.get("name") for s in f["skills_top"][:3] if s.get("name")]
    if top_skills:
        bits.append("top skills: " + ", ".join(top_skills))

    if f["location"]:
        bits.append(f"based in {f['location']}")
    if f["notice_period_days"] is not None:
        bits.append(f"{int(f['notice_period_days'])}-day notice")

    if f["disqualifier_penalty"] > 0.3:
        bits.append("some JD fit concerns flagged on review")
    if not f["open_to_work"]:
        bits.append("not currently marked open-to-work, a risk factor")
    if float(f["recruiter_response_rate"] or 0) < 0.2:
        bits.append("low historical recruiter response rate")

    reasoning = "; ".join(bits) + "."
    return reasoning[:400]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="candidates.jsonl")
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--top_n", type=int, default=100)
    args = parser.parse_args()

    t_start = time.time()
    print(f"[1/5] Loading candidates from {args.candidates} ...")
    candidates = load_candidates(args.candidates)
    print(f"      Loaded {len(candidates)} candidates in {time.time()-t_start:.1f}s")

    t1 = time.time()
    print("[2/5] Extracting features ...")
    feats = [extract_features(c) for c in candidates]
    print(f"      Done in {time.time()-t1:.1f}s")

    t2 = time.time()
    print("[3/5] Computing semantic similarity (TF-IDF cosine) ...")
    sims = semantic_scores(feats, JD_FULL_TEXT)
    print(f"      Done in {time.time()-t2:.1f}s")

    t3 = time.time()
    print("[4/5] Scoring and ranking ...")
    for f, s in zip(feats, sims):
        f["semantic_score"] = float(s)
        f["final_score"] = composite_score(f, float(s))

    honeypot_flagged = sum(1 for f in feats if f["is_honeypot_suspect"])
    print(f"      Flagged {honeypot_flagged} candidates as honeypot-suspect (pushed to bottom).")

    # Primary sort: final_score descending. Secondary sort (tie-break):
    # candidate_id ascending, per spec section 3 ("break score ties
    # deterministically ... or by candidate_id ascending").
    feats.sort(key=lambda f: (-f["final_score"], f["candidate_id"]))
    top = feats[: args.top_n]

    # Round first, then group consecutive equal-score runs and sort each run
    # by candidate_id ascending (rounding can create ties that didn't exist
    # in the unrounded scores).
    rounded = [round(t["final_score"], 4) for t in top]
    paired = list(zip(top, rounded))
    final_order = []
    i = 0
    while i < len(paired):
        j = i
        while j + 1 < len(paired) and paired[j + 1][1] == paired[i][1]:
            j += 1
        group = sorted(paired[i : j + 1], key=lambda p: p[0]["candidate_id"])
        final_order.extend(group)
        i = j + 1
    top = [g[0] for g in final_order]
    scores = [g[1] for g in final_order]
    # enforce strict non-increase across group boundaries (already true by
    # construction since groups were sorted by score descending originally)
    print(f"      Done in {time.time()-t3:.1f}s")

    t4 = time.time()
    print(f"[5/5] Writing {args.out} ...")
    with open(args.out, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for i, (feat, score) in enumerate(zip(top, scores), start=1):
            reasoning = build_reasoning(feat, i)
            writer.writerow([feat["candidate_id"], i, round(score, 4), reasoning])
    print(f"      Done in {time.time()-t4:.1f}s")

    total = time.time() - t_start
    print(f"\nTOTAL runtime: {total:.1f}s (budget: 300s)")
    if total > 300:
        print("WARNING: exceeded 5-minute compute budget!", file=sys.stderr)


if __name__ == "__main__":
    main()
