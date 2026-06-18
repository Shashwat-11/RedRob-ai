#!/usr/bin/env python3
"""
Redrob AI — Intelligent Candidate Ranking
Streamlit Sandbox App

End-to-end candidate ranking pipeline for small samples (10–50 candidates).
Uses SentenceTransformer (all-MiniLM-L6-v2) for on-the-fly embeddings
and the same scoring pipeline as rank.py / precompute.py.

Run:
    pip install streamlit pandas altair
    streamlit run app.py
"""

# ── Stdlib imports ─────────────────────────────────────────────────────────
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Streamlit ──────────────────────────────────────────────────────────────
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    print("ERROR: streamlit is not installed. Run: pip install streamlit", file=sys.stderr)
    sys.exit(1)

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

# ── Import scoring functions from rank.py ──────────────────────────────────
try:
    from rank import (
        compute_structured_score,
        compute_behavioral_score,
        compute_penalty_multiplier,
        generate_reasoning,
        compute_cosine_similarity,
    )
    RANK_AVAILABLE = True
except ImportError as exc:
    RANK_AVAILABLE = False
    _rank_import_error = str(exc)

# ── Import feature-extraction from precompute.py ───────────────────────────
try:
    from precompute import extract_structured_features, build_rich_text, JD_TEXT
    PRECOMPUTE_AVAILABLE = True
except ImportError as exc:
    PRECOMPUTE_AVAILABLE = False
    _precompute_import_error = str(exc)
    # Fallback JD_TEXT so the app can at least show the description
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

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Redrob AI - Candidate Ranking",
    page_icon="\U0001f3af",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS for professional styling ───────────────────────────────────────────
st.markdown("""
<style>
    /* Metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 16px;
    }
    [data-testid="stMetric"] label {
        color: #a8a8b3 !important;
        font-size: 0.8rem;
    }
    [data-testid="stMetricValue"] {
        color: #e94560 !important;
        font-weight: 700;
    }
    /* Title */
    h1 {
        background: linear-gradient(90deg, #e94560, #0f3460);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    /* Button */
    .stButton > button {
        background: linear-gradient(90deg, #e94560, #c23152) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(233, 69, 96, 0.4);
    }
    /* Score gradient in table */
    .high-score { color: #00c853; font-weight: 700; }
    .mid-score  { color: #ffd600; font-weight: 600; }
    .low-score  { color: #ff5252; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# MODEL LOADING  (cached to avoid reload on every interaction)
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
def load_embedding_model():
    """Load and cache the SentenceTransformer model. Called once per session."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def _get_sample_path() -> Path:
    """Resolve path to built-in sample candidates JSON file."""
    return (
        Path(__file__).parent
        / "data"
        / "[PUB] India_runs_data_and_ai_challenge"
        / "India_runs_data_and_ai_challenge"
        / "sample_candidates.json"
    )


def _get_jsonl_path() -> Path:
    """Resolve path to the full candidates.jsonl dataset."""
    return (
        Path(__file__).parent
        / "data"
        / "[PUB] India_runs_data_and_ai_challenge"
        / "India_runs_data_and_ai_challenge"
        / "candidates.jsonl"
    )


def load_sample_candidates() -> List[Dict[str, Any]]:
    """Load the built-in sample candidates (50 profiles shipped with the challenge)."""
    sample_path = _get_sample_path()
    if not sample_path.exists():
        return []
    with open(sample_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner="Reading candidates from disk (this may take a moment)...", max_entries=1)
def load_jsonl_cached(jsonl_path: str, limit: int = 0) -> List[Dict[str, Any]]:
    """Read candidates from a JSONL file, optionally limited to `limit` rows."""
    candidates = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            candidates.append(json.loads(line))
            if limit and len(candidates) >= limit:
                break
    return candidates


def parse_uploaded_file(uploaded_file) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Parse an uploaded .json or .jsonl file into a list of candidate dicts.

    Returns (candidates, error_message).  error_message is None on success.
    """
    raw = uploaded_file.read().decode("utf-8", errors="replace")
    if not raw.strip():
        return [], "Uploaded file is empty."

    # ── Try JSON array ──
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data, None
    except json.JSONDecodeError:
        pass

    # ── Try JSONL (one JSON object per line) ──
    candidates: List[Dict[str, Any]] = []
    for line_no, line in enumerate(raw.strip().split("\n"), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            candidates.append(json.loads(stripped))
        except json.JSONDecodeError:
            return [], f"Invalid JSON on line {line_no}: {stripped[:80]}..."
    return candidates, None


def validate_candidate(candidate: Dict[str, Any]) -> bool:
    """Return True if the candidate dict has the minimum required top-level keys."""
    return isinstance(candidate, dict) and "candidate_id" in candidate and "profile" in candidate


# ═══════════════════════════════════════════════════════════════════════════
# RANKING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_pipeline(
    candidates: List[Dict[str, Any]],
    progress_bar=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Execute the full 5-stage ranking pipeline on-the-fly.

    Parameters
    ----------
    candidates : list[dict]
        List of candidate records (matching the challenge schema).
    progress_bar : streamlit.delta_generator or None
        Optional Streamlit progress bar.

    Returns
    -------
    results : list[dict]
        Ranked candidates with keys: rank, candidate_id, title, years_exp,
        score, reasoning, semantic, structured, behavioral.
    timings : dict[str, float]
        Wall-clock time for each pipeline stage.
    """
    timings: Dict[str, float] = {}
    n = len(candidates)

    # ── 0. Build rich texts ───────────────────────────────────────────────
    t0 = time.time()
    texts = [build_rich_text(c) for c in candidates]
    timings["Text Building"] = time.time() - t0
    if progress_bar:
        progress_bar.progress(0.08, "Built rich texts...")

    # ── 0.5  Embedding generation ─────────────────────────────────────────
    t0 = time.time()
    model = load_embedding_model()
    all_texts = texts + [JD_TEXT]
    embeddings_all = model.encode(
        all_texts,
        batch_size=32,
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    candidate_embeddings = embeddings_all[:n].astype(np.float32)
    jd_embedding = embeddings_all[n].astype(np.float32)
    timings["Embedding Generation"] = time.time() - t0
    if progress_bar:
        progress_bar.progress(0.20, "Generated embeddings...")

    # ── Stage 1: Semantic Similarity ──────────────────────────────────────
    t0 = time.time()
    semantic_scores = compute_cosine_similarity(jd_embedding, candidate_embeddings)
    timings["Stage 1 — Semantic Similarity"] = time.time() - t0
    if progress_bar:
        progress_bar.progress(0.30, "Computed semantic similarity...")

    # ── Stage 2: Structured Feature Scoring ───────────────────────────────
    t0 = time.time()
    structured_scores = np.empty(n, dtype=np.float32)
    features_list: List[Dict[str, Any]] = []
    for i, cand in enumerate(candidates):
        feat = extract_structured_features(cand)
        features_list.append(feat)
        structured_scores[i] = compute_structured_score(feat)
    timings["Stage 2 — Structured Scoring"] = time.time() - t0
    if progress_bar:
        progress_bar.progress(0.50, "Computed structured scores...")

    # ── Stage 3: Behavioral Scoring ───────────────────────────────────────
    t0 = time.time()
    behavioral_scores = np.empty(n, dtype=np.float32)
    for i, feat in enumerate(features_list):
        behavioral_scores[i] = compute_behavioral_score(feat)
    timings["Stage 3 — Behavioral Scoring"] = time.time() - t0
    if progress_bar:
        progress_bar.progress(0.65, "Computed behavioral scores...")

    # ── Stage 4: Final Composite + Penalties ──────────────────────────────
    t0 = time.time()
    final_scores = np.empty(n, dtype=np.float32)
    penalty_count = 0
    for i in range(n):
        feat = features_list[i]
        raw = (
            semantic_scores[i] * 0.35
            + structured_scores[i] * 0.50
            + behavioral_scores[i] * 0.15
        )
        mult = compute_penalty_multiplier(feat)
        if mult < 0.999:
            penalty_count += 1
        final_scores[i] = raw * mult
    timings["Stage 4 — Penalties + Composite"] = time.time() - t0
    if progress_bar:
        progress_bar.progress(0.80, "Applied penalties...")

    # ── Stage 5: Ranking + Reasoning ──────────────────────────────────────
    t0 = time.time()
    scored = [(i, float(final_scores[i]), candidates[i]["candidate_id"]) for i in range(n)]
    scored.sort(key=lambda x: (-x[1], x[2]))

    top_k = min(20, n)
    results: List[Dict[str, Any]] = []
    for rank_idx in range(top_k):
        orig_idx = scored[rank_idx][0]
        score = scored[rank_idx][1]
        cid = scored[rank_idx][2]
        feat = features_list[orig_idx]
        profile = candidates[orig_idx].get("profile", {})

        meta = {
            "current_title": str(profile.get("current_title", "Professional")),
            "years_of_experience": float(profile.get("years_of_experience", 0)),
        }

        reasoning = generate_reasoning(cid, feat, meta, {}, rank_idx + 1)

        results.append({
            "rank": rank_idx + 1,
            "candidate_id": cid,
            "title": str(profile.get("current_title", "Unknown")),
            "years_exp": float(profile.get("years_of_experience", 0)),
            "score": round(score, 6),
            "reasoning": reasoning,
            "semantic": round(float(semantic_scores[orig_idx]), 4),
            "structured": round(float(structured_scores[orig_idx]), 4),
            "behavioral": round(float(behavioral_scores[orig_idx]), 4),
        })

    # Ensure strictly non-increasing scores (deterministic tie-breaking)
    for i in range(1, len(results)):
        if results[i]["score"] >= results[i - 1]["score"]:
            results[i]["score"] = round(results[i - 1]["score"] - 1e-5, 6)
        if results[i]["score"] < 0:
            results[i]["score"] = 0.0

    timings["Stage 5 — Ranking + Reasoning"] = time.time() - t0
    timings["TOTAL"] = sum(v for k, v in timings.items() if k != "TOTAL")
    if progress_bar:
        progress_bar.progress(1.0, "Complete!")

    return results, timings, penalty_count


# ═══════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def display_timing_chart(timings: Dict[str, float]) -> None:
    """Render an Altair horizontal bar chart of pipeline stage timings."""
    try:
        import altair as alt
    except ImportError:
        st.warning("Install `altair` for timing visualisation (`pip install altair`).")
        return

    stage_data = [
        {"Stage": k, "Seconds": round(v, 2)}
        for k, v in timings.items()
        if k != "TOTAL"
    ]
    chart_df = pd.DataFrame(stage_data)

    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Seconds:Q", title="Time (seconds)", axis=alt.Axis(grid=True)),
            y=alt.Y("Stage:N", sort="-x", title=None),
            color=alt.Color(
                "Stage:N",
                scale=alt.Scale(scheme="redblue"),
                legend=None,
            ),
            tooltip=["Stage", "Seconds"],
        )
        .properties(height=35 * len(stage_data))
    )
    st.altair_chart(chart, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.title("\U0001f3af  Redrob AI — Intelligent Candidate Ranking")
    st.markdown(
        """
        **Senior AI Engineer Role**  ·  Series-A Talent Intelligence Platform  ·  Pune / Noida, India (Hybrid)

        This sandbox runs the **full 5-stage ranking pipeline** end-to-end on small candidate samples
        (10–50 profiles).  Embeddings are generated on-the-fly with `all-MiniLM-L6-v2` — no
        pre-computed artifacts required.
        """
    )
    st.markdown("---")

    # ── Pre-flight checks ─────────────────────────────────────────────────
    if not RANK_AVAILABLE:
        st.error(
            f"**rank.py import failed:** `{_rank_import_error}`.  "
            "Make sure `rank.py` is in the working directory."
        )
        st.stop()
    if not PRECOMPUTE_AVAILABLE:
        st.error(
            f"**precompute.py import failed:** `{_precompute_import_error}`.  "
            "Make sure `precompute.py` is in the working directory and `tqdm` is installed."
        )
        st.stop()
    if not PANDAS_AVAILABLE:
        st.error("**pandas** is not installed. Run `pip install pandas` to continue.")
        st.stop()

    # ── Sidebar / Data Source ──────────────────────────────────────────────
    jsonl_path = _get_jsonl_path()
    jsonl_available = jsonl_path.exists()

    col_upload, col_load = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Candidate Data  (`.json` or `.jsonl`)",
            type=["json", "jsonl"],
            key="candidate_upload",
            help=(
                "Upload a JSON array of candidate objects, or a JSONL file "
                "with one candidate per line.  Must match the challenge schema. "
                f"Max 200MB via upload — use 'Load from disk' for the full dataset."
            ),
        )
    with col_load:
        use_sample = st.checkbox("Use built-in sample data", value=True,
                                disabled=uploaded_file is not None,
                                help="50 profiles from sample_candidates.json")
        if jsonl_available:
            load_jsonl = st.checkbox("Load from disk (candidates.jsonl)",
                                     value=False,
                                     disabled=uploaded_file is not None,
                                     help="Full 100K dataset — loads first 100 for speed")
            jsonl_limit = st.number_input("Max candidates to load",
                                          min_value=10, max_value=1000,
                                          value=100, step=10,
                                          disabled=not load_jsonl)

    # ── CTA ───────────────────────────────────────────────────────────────
    run_clicked = st.button(
        "\U0001f680  Run Ranking Pipeline", type="primary", use_container_width=True, key="run_button"
    )

    # ── Pre-run state ─────────────────────────────────────────────────────
    if not run_clicked:
        st.info(
            "Choose a data source above and click **Run Ranking** to start the pipeline."
        )
        with st.expander("\U0001f4cb  Preview data source", expanded=True):
            if uploaded_file:
                preview_candidates, _ = parse_uploaded_file(uploaded_file)
                label = "uploaded file"
            elif jsonl_available and load_jsonl:
                preview_candidates = load_jsonl_cached(str(jsonl_path), limit=1)
                label = "candidates.jsonl (1st candidate)"
            else:
                preview_candidates = load_sample_candidates()
                label = "built-in sample data"
            if preview_candidates:
                st.write(f"**{len(preview_candidates)}** candidates available in {label}.")
                st.json(preview_candidates[0], expanded=False)
            else:
                st.warning("No data available.")
        return

    # ═══════════════════════════════════════════════════════════════════════
    # LOAD & VALIDATE
    # ═══════════════════════════════════════════════════════════════════════

    # Determine data source
    if uploaded_file is not None:
        with st.spinner("Parsing uploaded file..."):
            candidates, parse_error = parse_uploaded_file(uploaded_file)
        if parse_error:
            st.error(f"**Parse error:** {parse_error}")
            return
        if not candidates:
            st.error("No valid candidates found in the uploaded file.")
            return
    elif jsonl_available and load_jsonl:
        with st.spinner(f"Reading up to {jsonl_limit} candidates from candidates.jsonl..."):
            candidates = load_jsonl_cached(str(jsonl_path), limit=jsonl_limit)
        if not candidates:
            st.error("No candidates loaded from candidates.jsonl.")
            return
    elif use_sample:
        candidates = load_sample_candidates()
    else:
        st.warning("Upload a file, enable sample data, or load from disk.")
        return

    # Validate candidates
    valid: List[Dict[str, Any]] = []
    for c in candidates:
        if validate_candidate(c):
            valid.append(c)

    if not valid:
        st.error("No valid candidates found. Each candidate must have `candidate_id` and `profile` fields.")
        return

    # Limit for sandbox performance
    MAX_CANDIDATES = 50
    if len(valid) > MAX_CANDIDATES:
        st.warning(
            f"Dataset contains **{len(valid)}** candidates.  "
            f"Limiting to **{MAX_CANDIDATES}** for sandbox performance."
        )
        valid = valid[:MAX_CANDIDATES]

    st.info(f"\U0001f4ca  Loaded **{len(valid)}** valid candidates for ranking.")

    # ═══════════════════════════════════════════════════════════════════════
    # RUN PIPELINE
    # ═══════════════════════════════════════════════════════════════════════

    progress_bar = st.progress(0, "Initialising pipeline...")

    try:
        pipeline_start = time.time()
        results, timings, penalty_count = run_pipeline(valid, progress_bar=progress_bar)
        pipeline_wall = time.time() - pipeline_start
    except Exception as exc:
        st.error(f"**Pipeline error:** {exc}")
        st.exception(exc)
        return

    # Update timings with actual wall clock
    timings["TOTAL (wall)"] = round(pipeline_wall, 2)

    # ═══════════════════════════════════════════════════════════════════════
    # DISPLAY RESULTS
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown("---")
    st.subheader("\U0001f4ca  Pipeline Results")

    # ── Metric cards ──────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Candidates Ranked", len(results))
    with col2:
        st.metric("Top Score", f"{results[0]['score']:.4f}")
    with col3:
        st.metric("Total Time", f"{pipeline_wall:.1f}s")
    with col4:
        penalty_pct = (penalty_count / len(valid)) * 100 if valid else 0
        st.metric("Penalty Rate", f"{penalty_pct:.0f}%",
                  help=f"{penalty_count} candidates received penalty multipliers")

    # ── Timing breakdown ──────────────────────────────────────────────────
    with st.expander("\u23f1\ufe0f  Pipeline Stage Timing Breakdown", expanded=True):
        col_t1, col_t2 = st.columns([1, 2])
        with col_t1:
            timing_rows = [
                {"Stage": k, "Time (s)": f"{v:.2f}"}
                for k, v in timings.items()
            ]
            st.dataframe(
                pd.DataFrame(timing_rows),
                hide_index=True,
                use_container_width=True,
            )
        with col_t2:
            display_timing_chart(timings)

    # ── Score distribution ────────────────────────────────────────────────
    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        st.metric("Avg Semantic Score", f"{np.mean([r['semantic'] for r in results]):.3f}")
    with col_d2:
        st.metric("Avg Structured Score", f"{np.mean([r['structured'] for r in results]):.3f}")
    with col_d3:
        st.metric("Avg Behavioral Score", f"{np.mean([r['behavioral'] for r in results]):.3f}")

    # ── Results table ─────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader(f"\U0001f3c6  Top {len(results)} Ranked Candidates")

    # Build display DataFrame
    display_df = pd.DataFrame([
        {
            "Rank": r["rank"],
            "Candidate ID": r["candidate_id"],
            "Title": r["title"],
            "Yrs Exp": f"{r['years_exp']:.1f}",
            "Score": r["score"],
            "Semantic": r["semantic"],
            "Structured": r["structured"],
            "Behavioral": r["behavioral"],
            "Reasoning": r["reasoning"],
        }
        for r in results
    ])

    # Apply row-level score colouring
    def _row_style(row: pd.Series) -> List[str]:
        score = row.get("Score", 0)
        if score >= 0.85:
            bg = "rgba(0, 200, 83, 0.12)"
        elif score >= 0.5:
            bg = "rgba(255, 214, 0, 0.08)"
        else:
            bg = "rgba(255, 82, 82, 0.06)"
        return [f"background-color: {bg}"] * len(row)

    try:
        styled = display_df.style.apply(_row_style, axis=1).format(
            {"Score": "{:.4f}", "Semantic": "{:.3f}", "Structured": "{:.3f}", "Behavioral": "{:.3f}"}
        )
        st.dataframe(
            styled,
            column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "Candidate ID": st.column_config.TextColumn(width="medium"),
                "Title": st.column_config.TextColumn(width="medium"),
                "Yrs Exp": st.column_config.TextColumn(width="small"),
                "Score": st.column_config.NumberColumn(format="%.4f", width="small"),
                "Semantic": st.column_config.NumberColumn(format="%.3f", width="small"),
                "Structured": st.column_config.NumberColumn(format="%.3f", width="small"),
                "Behavioral": st.column_config.NumberColumn(format="%.3f", width="small"),
                "Reasoning": st.column_config.TextColumn(width="large"),
            },
            hide_index=True,
            use_container_width=True,
            height=min(38 * len(display_df) + 38, 600),
        )
    except Exception:
        # Fallback: plain dataframe if styling fails
        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True,
        )

    # ── Download ──────────────────────────────────────────────────────────
    csv_data = display_df.to_csv(index=False)
    st.download_button(
        label="\U0001f4e5  Download Results (CSV)",
        data=csv_data,
        file_name="redrob_candidate_ranking.csv",
        mime="text/csv",
    )

    # ── Footer ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        f"Redrob AI  ·  Candidate Ranking Challenge  ·  Sandbox App  ·  "
        f"Pipeline completed in {pipeline_wall:.1f}s"
    )


if __name__ == "__main__":
    main()
