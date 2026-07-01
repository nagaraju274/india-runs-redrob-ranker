"""
app.py — Streamlit sandbox for the Redrob Hackathon ranker.

Deploy this on Streamlit Cloud (streamlit.io/cloud, free tier) pointing at
your GitHub repo, with this file as the entry point. It lets a reviewer
upload a small candidate sample (<=100 candidates, e.g. sample_candidates.json
from the hackathon bundle, converted to .jsonl) and see the ranker run
end-to-end, satisfying the spec's Section 10.5 sandbox requirement.

It does NOT need to handle the full 100K pool -- that's verified separately
at Stage 3 by the organizers running rank.py directly against the full file.

Run locally with: streamlit run app.py
"""

import json
import time

import pandas as pd
import streamlit as st

from rank import (
    extract_features, semantic_scores, composite_score, build_reasoning,
)
from jd_requirements import JD_FULL_TEXT

st.set_page_config(page_title="Redrob Candidate Ranker — Sandbox", layout="wide")

st.title("Redrob Candidate Ranker — Sandbox")
st.caption(
    "Upload a small candidate sample (.jsonl, one JSON object per line, "
    "or a .json array — up to 100 candidates) to see the ranking pipeline "
    "run end-to-end. This is a small-sample sanity check, not the full "
    "100K-candidate pipeline (see rank.py for that)."
)

uploaded = st.file_uploader(
    "Candidate sample (.jsonl or .json — try sample_candidates.json from the hackathon bundle)",
    type=["jsonl", "json"],
)

if uploaded is not None:
    raw = uploaded.read().decode("utf-8")
    try:
        if uploaded.name.endswith(".json"):
            candidates = json.loads(raw)
        else:
            candidates = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except Exception as e:
        st.error(f"Could not parse file: {e}")
        st.stop()

    candidates = candidates[:100]
    st.write(f"Loaded {len(candidates)} candidates.")

    t0 = time.time()
    with st.spinner("Extracting features..."):
        feats = [extract_features(c) for c in candidates]

    with st.spinner("Computing semantic similarity..."):
        sims = semantic_scores(feats, JD_FULL_TEXT)

    for f, s in zip(feats, sims):
        f["semantic_score"] = float(s)
        f["final_score"] = composite_score(f, float(s))

    feats.sort(key=lambda f: (-f["final_score"], f["candidate_id"]))
    n_show = min(len(feats), 100)
    top = feats[:n_show]

    rows = []
    for i, f in enumerate(top, start=1):
        rows.append({
            "candidate_id": f["candidate_id"],
            "rank": i,
            "score": round(f["final_score"], 4),
            "reasoning": build_reasoning(f, i),
            "honeypot_suspect": f["is_honeypot_suspect"],
        })
    df = pd.DataFrame(rows)
    elapsed = time.time() - t0

    st.success(f"Ranked {len(df)} candidates in {elapsed:.2f}s")
    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download ranked CSV", csv, "ranked_sample.csv", "text/csv")
else:
    st.info(
        "No file uploaded yet. Try the hackathon bundle's "
        "`sample_candidates.json` (first 50 candidates) to see it run."
    )
