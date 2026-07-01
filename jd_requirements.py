"""
jd_requirements.py

Structured, human-encoded representation of the Senior AI Engineer (Founding Team)
job description at Redrob AI. This file exists because the JD explicitly warns:
"The right answer is not 'find candidates whose skills section contains the most
AI keywords.'" A pure embedding similarity score will fall for keyword stuffers.
So we encode the JD's actual hard requirements, disqualifiers, and preferences
as structured rules that run alongside the semantic signal.

This is intentionally hand-curated (not LLM-generated at ranking time) so it
runs in milliseconds with zero network calls, satisfying the compute constraints.
"""

# Hard "must have" capability areas (semantic concepts, matched via skills + text)
MUST_HAVE_AREAS = {
    "embeddings_retrieval": [
        "sentence-transformers", "sentence transformers", "embeddings", "embedding",
        "openai embeddings", "bge", "e5", "dense retrieval", "semantic search",
        "vector search", "retrieval"
    ],
    "vector_db_hybrid_search": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch",
        "faiss", "vector database", "hybrid search", "bm25"
    ],
    "python": ["python"],
    "eval_frameworks": [
        "ndcg", "mrr", "map", "a/b test", "ab test", "offline evaluation",
        "online evaluation", "evaluation framework", "precision@", "recall@"
    ],
}

# Nice-to-have (soft boost, not required)
NICE_TO_HAVE = [
    "lora", "qlora", "peft", "fine-tuning", "fine tuning",
    "learning to rank", "learning-to-rank", "xgboost", "neural ranking",
    "hr-tech", "recruiting tech", "marketplace",
    "distributed systems", "large-scale inference", "low-latency inference",
    "open source", "open-source", "github",
]

# Explicit disqualifying signals from the JD's "do NOT want" section.
# These are matched heuristically against career_history / profile text.
CONSULTING_FIRMS = [
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini"
]

# Title patterns suggesting "architecture/tech-lead only, hasn't coded in 18mo"
NON_CODING_SENIOR_TITLES = [
    "engineering manager", "director of engineering", "vp engineering",
    "vp of engineering", "head of engineering", "chief technology officer", "cto"
]

# Pure research / academia signals (career has no production deployment)
RESEARCH_ONLY_SIGNALS = [
    "research scientist", "research associate", "postdoctoral", "post-doctoral",
    "phd researcher", "academic researcher", "research fellow"
]

# Domains the JD explicitly says are a mismatch unless paired with NLP/IR
OFF_DOMAIN_SIGNALS = ["computer vision", "speech recognition", "robotics"]
NLP_IR_RESCUE_SIGNALS = ["nlp", "natural language processing", "information retrieval",
                          "ir ", "search", "ranking", "retrieval"]

# Framework-tutorial / "LangChain demo" red flag — recent-only AI exposure
LANGCHAIN_SHALLOW_SIGNALS = ["langchain", "llamaindex", "llama index"]

# Preferred locations (JD: Pune/Noida preferred; Hyderabad/Pune/Mumbai/Delhi NCR welcome)
PREFERRED_LOCATIONS_TIER1 = ["pune", "noida"]
PREFERRED_LOCATIONS_TIER2 = ["hyderabad", "mumbai", "delhi", "ncr", "gurugram", "gurgaon", "new delhi"]

# Ideal experience band (soft, not hard cutoff — JD explicitly says flexible)
IDEAL_MIN_YOE = 5
IDEAL_MAX_YOE = 9
SOFT_MIN_YOE = 3  # below this, AI engineering judgment is unlikely yet
SOFT_MAX_YOE = 15  # above this with no production signal, treat cautiously (overqualified/mismatch)

# Notice period: JD wants sub-30 days ideally, 30+ raises the bar
IDEAL_NOTICE_DAYS = 30

# JD's own description of the ideal candidate, used as a dense semantic anchor
# for the embedding/TF-IDF similarity component (separate from the rule scoring).
JD_FULL_TEXT = """
Senior AI Engineer, Founding Team, at Redrob AI, a Series A AI-native talent
intelligence platform based in Pune and Noida, India. The role owns the
intelligence layer of the product: ranking, retrieval, and matching systems
that decide what recruiters see when they search for candidates and what
candidates see when they search for roles.

The ideal candidate has production experience with embeddings-based retrieval
systems (sentence-transformers, OpenAI embeddings, BGE, E5, or similar)
deployed to real users, handling embedding drift, index refresh, and
retrieval-quality regression in production. They have production experience
with vector databases or hybrid search infrastructure such as Pinecone,
Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, or FAISS. They write
strong, high quality Python. They have hands-on experience designing
evaluation frameworks for ranking systems: NDCG, MRR, MAP, offline-to-online
correlation, A/B test interpretation.

They have shipped at least one end-to-end ranking, search, or recommendation
system to real users at meaningful scale, at a product company rather than a
pure consulting or services environment. They have strong opinions about
retrieval (hybrid vs dense), evaluation (offline vs online), and LLM
integration (when to fine-tune vs prompt), and can defend them with reference
to systems they actually built. Roughly 5 to 9 years of total experience,
with several of those years specifically in applied ML or AI roles, is a
reasonable fit, though the company is explicit that this is a guideline and
not a hard cutoff.

They are scrappy and product-minded: willing to ship a working ranker in a
week even if the underlying ML is suboptimal, in order to learn from real
users. They are comfortable owning ambiguous problems rather than working
from a fixed spec. They are based in or willing to relocate to Pune or Noida,
with Hyderabad, Mumbai, and Delhi NCR also welcome. They have a short or
negotiable notice period.

The company explicitly does not want candidates whose entire career has been
in pure academic research without production deployment, candidates whose AI
experience is only recent LangChain-to-OpenAI tutorial-style work without
deeper pre-LLM-era production ML experience, senior engineers who have not
personally written production code in the last 18 months because they moved
into pure architecture or tech-lead roles, candidates who job-hop every 1.5
years chasing titles, candidates whose entire career has been at large IT
services and consulting firms such as TCS, Infosys, Wipro, Accenture,
Cognizant, or Capgemini with no product company experience, and candidates
whose core expertise is computer vision, speech, or robotics without
meaningful NLP or information retrieval exposure.
"""
