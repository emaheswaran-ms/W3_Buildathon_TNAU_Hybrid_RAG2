"""Phase 11: Streamlit TNAU Hybrid RAG Chatbot.

Run from the existing project directory:
    python -m streamlit run app.py

Uses the unchanged Phase 10 RAGChatbot and all earlier retrieval modules.
"""

from datetime import datetime, timezone
import json
import re
from urllib.parse import urlsplit
from uuid import uuid4

import pandas as pd
import streamlit as st

from answer_generator import RAGChatbot, MODEL


# STEP 1 - Page configuration and minimal presentation styling.
st.set_page_config(
    page_title="TNAU Scheme Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Static CSS only. Never interpolate user or model output into HTML.
st.markdown("""
<style>
    .block-container { max-width: 1180px; padding-top: 2.5rem; padding-bottom: 2rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(100, 125, 110, .18); }
    [data-testid="stChatMessage"] { border-radius: 12px; }
    h1 { letter-spacing: -0.035em; }
    [data-testid="stMetricValue"] { font-size: 1.55rem; }
    [data-testid="stMetricLabel"] { font-size: .85rem; }
</style>
""", unsafe_allow_html=True)

SOURCE_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs"
MODE_LABELS = {
    "vector": "Vector RAG",
    "graph": "Knowledge Graph RAG",
    "hybrid": "Hybrid RAG",
    "compare": "Compare all three modes",
}
REGION_LABELS = {
    "auto": "Automatic",
    "all": "Tamil Nadu + Central",
    "tn": "Tamil Nadu state schemes",
    "central": "Central schemes",
}
LANGUAGE_LABELS = {"auto": "Automatic", "en": "English", "ta": "தமிழ் (Tamil)"}
STATUS_LABELS = {
    "answered": "Answer available",
    "partial": "Partial answer",
    "insufficient": "Insufficient evidence",
    "refused": "Unable to answer",
}
HISTORY_LIMIT = 30


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def escape_md(text):
    """Show untrusted text as text, rather than executable HTML or Markdown links."""
    return re.sub(r"([\\`*_{}\[\]()#+!<>|])", r"\\\1", str(text))


def safe_answer(text):
    # Keep the application-generated list formatting, escape all content.
    return "\n".join("- " + escape_md(line[2:]) if line.startswith("- ")
                     else escape_md(line) for line in str(text).splitlines())


def mode_from_toggles(vector, graph, compare):
    if vector and graph:
        return "compare" if compare else "hybrid"
    if vector:
        return "vector"
    if graph:
        return "graph"
    return None


def seconds(ms):
    return None if ms is None else round(ms / 1000, 3)


def time_label(ms):
    return "—" if ms is None else f"{ms / 1000:.2f} s"


def int_label(value):
    return "—" if value is None else f"{int(value):,}"


def trusted_tnau_url(url):
    """Only make links clickable when they point to a TNAU website."""
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        return (
            parsed.scheme in ("http", "https")
            and (host == "tnau.ac.in" or host.endswith(".tnau.ac.in"))
            and parsed.username is None and parsed.password is None
            and not any(c.isspace() for c in url)
        )
    except (TypeError, ValueError):
        return False


# STEP 2 - Chat history is local to the current Streamlit browser session.
if "rag_history" not in st.session_state:
    st.session_state.rag_history = []


def export_history():
    return json.dumps({
        "schema_version": 1, "exported_utc": utc_now(),
        "source": SOURCE_URL, "turns": st.session_state.rag_history,
    }, ensure_ascii=False, indent=2, allow_nan=False)


# STEP 3 - Sidebar controls. No retrieval or LLM calls occur on a rerun.
with st.sidebar:
    st.header("TNAU Scheme Assistant")
    st.caption("Tamil Nadu and Central agricultural schemes")
    view = st.radio("View", ["AI Chatbot", "Session Performance"], key="view")
    st.divider()

    st.subheader("Retrieval engines")
    enable_vector = st.toggle("Vector RAG · FAISS", value=True, key="enable_vector")
    enable_graph = st.toggle("Knowledge Graph RAG · Neo4j", value=True, key="enable_graph")
    compare_all = st.toggle(
        "Compare all three modes", value=False, key="compare_all",
        disabled=not (enable_vector and enable_graph),
        help="Runs both retrieval backends once, then generates three separate answers.",
    )
    mode = mode_from_toggles(enable_vector, enable_graph, compare_all)

    if mode is None:
        st.warning("Enable at least one retrieval engine.")
    else:
        st.success(f"Active mode: {MODE_LABELS[mode]}")
        if mode == "compare":
            st.caption("Comparison can make up to three answer-generation API calls.")

    st.divider()
    region = st.selectbox(
        "Scheme category", list(REGION_LABELS), format_func=REGION_LABELS.get,
        key="region",
    )
    language = st.selectbox(
        "Answer language", list(LANGUAGE_LABELS), format_func=LANGUAGE_LABELS.get,
        key="language",
    )
    show_sources = st.toggle("Show cited source evidence", value=True, key="show_sources")
    show_diagnostics = st.toggle("Show retrieval diagnostics", value=True, key="show_diagnostics")

    with st.expander("Advanced retrieval settings"):
        vector_top_k = st.slider("Vector Top-K (chunks)", 1, 30, 5, disabled=not enable_vector)
        graph_top_k = st.slider("Graph Top-K (facts)", 1, 30, 8, disabled=not enable_graph)
        context_top_k = st.slider("Maximum final context chunks", 1, 30, 10)
        context_tokens = st.slider("Context token budget (estimated)", 1000, 12000, 6000, 500)
        output_tokens = st.slider("Maximum answer tokens", 500, 4000, 1800, 100)
        use_llm = st.toggle(
            "LLM query planning for Graph RAG", value=True, disabled=not enable_graph,
            help="Off uses keyword matching. The final answer still uses the OpenAI LLM.",
        )
        threshold_on = st.toggle("Minimum vector similarity", value=False, disabled=not enable_vector)
        threshold = st.slider("Cosine similarity threshold", -1.0, 1.0, 0.25, 0.05,
                              disabled=not (enable_vector and threshold_on))
        min_score = threshold if enable_vector and threshold_on else None
        st.caption("Rank fusion settings apply only in Hybrid RAG.")
        rrf_k = st.number_input("RRF smoothing constant", 1, 200, 60, 1,
                                disabled=not (enable_vector and enable_graph))
        vector_weight = st.number_input("Vector weight", 0.1, 3.0, 1.0, 0.1,
                                        disabled=not (enable_vector and enable_graph))
        graph_weight = st.number_input("Graph weight", 0.1, 3.0, 1.0, 0.1,
                                       disabled=not (enable_vector and enable_graph))

    st.divider()
    st.caption(f"Answer model: {MODEL}")
    st.caption("Connections are opened only when a question is submitted.")
    st.link_button("TNAU Agritech Portal", SOURCE_URL)

    if st.button("Clear conversation", key="clear_history", width="stretch",
                 disabled=not st.session_state.rag_history):
        st.session_state.rag_history = []
        st.rerun()
    if st.session_state.rag_history:
        st.download_button(
            "Download session JSON", data=export_history(),
            file_name="tnau_rag_session.json", mime="application/json",
            key="export_session", width="stretch", on_click="ignore",
        )


# STEP 4 - Answer, evidence and retrieval inspection components.
def render_sources(answer, key_prefix):
    sources = answer.get("sources", [])
    with st.expander(f"Cited sources ({len(sources)})"):
        if not sources:
            st.caption("No verified source citations were produced.")
            return
        for source in sources:
            with st.container(border=True):
                cid = source["chunk_id"]
                st.markdown(f"**{escape_md(cid)} · {escape_md(source['region'])}**")
                branches = " + ".join(MODE_LABELS.get(x, x) for x in source["retrieved_by"])
                st.caption(f"Retrieved by: {branches}")
                url = source.get("source", "")
                if trusted_tnau_url(url):
                    st.link_button(f"Open original source · {cid}", url, key=f"source_{key_prefix}_{cid}")
                else:
                    st.text(url)
                for quote in source["quotes"]:
                    st.caption(f"{source.get('source_file', 'source')} · "
                               f"lines {quote['source_line_start']}–{quote['source_line_end']}")
                    st.markdown(escape_md(quote["quote"]))


def metric_cards(answer):
    m = answer["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total response", time_label(m.get("total_response_ms")), border=True)
    c2.metric("Context chunks", int_label(m.get("llm_context_chunks")), border=True)
    c3.metric("Cited sources", int_label(m.get("cited_sources")), border=True)
    c4.metric("Answer tokens", int_label(m.get("answer_total_tokens")), border=True)


def fmt_number(value, places=3):
    return None if value is None else round(float(value), places)


def render_diagnostics(answer, key_prefix):
    retrieval = answer["retrieval"]
    metrics = answer["metrics"]
    context = answer["context"]
    supplied_chunks = set(context["supplied_chunk_ids"])
    supplied_facts = set(context["supplied_fact_ids"])

    with st.expander("Performance breakdown"):
        st.table([
            {"Metric": "Vector retrieval", "Value": time_label(metrics.get("vector_retrieval_ms"))},
            {"Metric": "Graph retrieval", "Value": time_label(metrics.get("graph_retrieval_ms"))},
            {"Metric": "RRF / context selection", "Value": time_label(metrics.get("fusion_ms"))},
            {"Metric": "LLM generation", "Value": time_label(metrics.get("llm_generation_ms"))},
            {"Metric": "Estimated context tokens", "Value": int_label(metrics.get("context_token_estimate"))},
            {"Metric": "Answer input tokens", "Value": int_label(metrics.get("answer_prompt_tokens"))},
            {"Metric": "Answer output tokens", "Value": int_label(metrics.get("answer_completion_tokens"))},
            {"Metric": "Embedding input tokens", "Value": int_label(metrics.get("embedding_input_tokens"))},
            {"Metric": "Graph planning input tokens", "Value": int_label(metrics.get("graph_planner_input_tokens"))},
            {"Metric": "Graph planning output tokens", "Value": int_label(metrics.get("graph_planner_output_tokens"))},
            {"Metric": "Common chunks", "Value": int_label(metrics.get("overlap_chunks"))},
            {"Metric": "Graph facts supplied", "Value": int_label(metrics.get("llm_context_graph_facts"))},
            {"Metric": "Quote-verified claims", "Value": int_label(metrics.get("verified_claims"))},
            {"Metric": "Rejected claims", "Value": int_label(metrics.get("rejected_claims"))},
        ])
        st.caption("Exact quote verification and timing are diagnostics, not measured answer accuracy.")
        if answer.get("rejected_claims"):
            st.write("Rejected claim reasons")
            st.json(answer["rejected_claims"], expanded=False)
        for note in retrieval.get("notes", []):
            st.caption(note)
        if context["omitted_chunk_ids"] or context["omitted_fact_ids"]:
            st.caption("Some selected chunks or graph facts were omitted to respect the context budget.")

    with st.expander("Inspect retrieved chunks and graph relationships"):
        candidates = retrieval.get("ranked_candidates", [])
        chunk_tab, fact_tab, plan_tab = st.tabs([
            "Ranked chunks", "Graph relationships", "Query plan"
        ])
        with chunk_tab:
            if not candidates:
                st.caption("No chunks were retrieved.")
            else:
                records = [{
                    "Rank": c["rank"], "Chunk ID": c["chunk_id"],
                    "Region": c["metadata"]["region"],
                    "Retrieved by": " + ".join(c["retrieved_by"]),
                    "Cosine": fmt_number(c.get("similarity_score"), 4),
                    "Graph rank": c.get("graph_rank"),
                    "RRF": fmt_number(c.get("rrf_score"), 6),
                    "Sent to LLM": c["chunk_id"] in supplied_chunks,
                } for c in candidates]
                st.dataframe(records, hide_index=True, width="stretch")
                by_id = {c["chunk_id"]: c for c in candidates}
                selected = st.selectbox("Inspect chunk text", list(by_id),
                                        key=f"inspect_{key_prefix}")
                st.text(by_id[selected]["text"])
                st.caption(f"Source lines {by_id[selected]['metadata'].get('source_line_start', '—')}–"
                           f"{by_id[selected]['metadata'].get('source_line_end', '—')}")
        with fact_tab:
            graph = retrieval.get("graph_result")
            facts = graph.get("facts", []) if graph else []
            if not facts:
                st.caption("No graph relationships in this retrieval mode.")
            else:
                st.dataframe([{
                    "Scheme": f["scheme_name"], "Component": f.get("component_name"),
                    "Relationship": f["relationship"], "Object": f["object_name"],
                    "Source chunks": ", ".join(f["chunk_ids"]),
                    "Relevance": f.get("relevance_score"),
                    "Sent to LLM": f["fact_id"] in supplied_facts,
                } for f in facts], hide_index=True, width="stretch")
        with plan_tab:
            graph = retrieval.get("graph_result")
            if graph is None:
                st.caption("The graph planner was not used.")
            else:
                st.json(graph["plan"], expanded=True)
                matched = graph.get("matched_entities", [])
                if matched:
                    st.dataframe([{
                        "Entity": e["name"], "Type": e["label"],
                        "Match score": e["match_score"], "Region": ", ".join(e["regions"]),
                    } for e in matched], hide_index=True, width="stretch")


def render_answer(answer, key_prefix):
    status = answer.get("status", "insufficient")
    label = STATUS_LABELS.get(status, status)
    st.caption(f"{MODE_LABELS[answer['mode']]} · {label} · "
               f"{LANGUAGE_LABELS.get(answer.get('language'), answer.get('language'))}")
    # The answer is already generated with citations by Phase 10.
    st.markdown(safe_answer(answer["answer"]), unsafe_allow_html=False)
    metric_cards(answer)
    if show_sources:
        render_sources(answer, key_prefix)
    if show_diagnostics:
        render_diagnostics(answer, key_prefix)


def comparison_frame(answers):
    return pd.DataFrame([{
        "Mode": MODE_LABELS[name],
        "Status": STATUS_LABELS.get(a["status"], a["status"]),
        "Retrieval (s)": seconds(a["metrics"].get("total_retrieval_ms")),
        "Generation (s)": seconds(a["metrics"].get("answer_generation_ms")),
        "Total (s)": seconds(a["metrics"].get("total_response_ms")),
        "Context chunks": a["metrics"].get("llm_context_chunks"),
        "Graph facts": a["metrics"].get("llm_context_graph_facts"),
        "Cited sources": a["metrics"].get("cited_sources"),
        "Answer tokens": a["metrics"].get("answer_total_tokens"),
        "Quote-verified claims": a["metrics"].get("verified_claims"),
    } for name, a in answers.items()])


def render_comparison(result, key_prefix):
    answers = result["answers"]
    frame = comparison_frame(answers)
    st.subheader("Compare retrieval modes")
    st.dataframe(frame, hide_index=True, width="stretch")
    st.bar_chart(
        frame, x="Mode", y=["Retrieval (s)", "Generation (s)"],
        stack=False, color=["#4386BC", "#27875D"],
    )
    st.caption("Actual durations for this question. Each backend ran once; its measured "
               "retrieval time is reused across the comparison. These are not accuracy scores.")
    tabs = st.tabs([MODE_LABELS[name] for name in ("vector", "graph", "hybrid")])
    for tab, name in zip(tabs, ("vector", "graph", "hybrid")):
        with tab:
            render_answer(answers[name], f"{key_prefix}_{name}")


def render_turn(turn):
    with st.chat_message("user"):
        st.markdown(escape_md(turn["question"]))
        st.caption(f"Requested mode: {MODE_LABELS[turn['mode']]} · "
                   f"{REGION_LABELS[turn['settings']['region']]}")
    with st.chat_message("assistant", avatar="🌾"):
        if turn.get("error"):
            st.error(turn["error"])
            return
        result = turn["result"]
        if result["mode"] == "compare":
            render_comparison(result, turn["id"])
        else:
            render_answer(result, turn["id"])


# STEP 5 - Build a session dashboard using only actual recorded responses.
def all_session_rows():
    rows = []
    for turn in st.session_state.rag_history:
        result = turn.get("result")
        if not result:
            continue
        answers = result["answers"] if result["mode"] == "compare" else {result["mode"]: result}
        for name, answer in answers.items():
            m = answer["metrics"]
            rows.append({
                "Question": turn["question"], "Mode": MODE_LABELS[name],
                "Status": answer["status"], "Retrieval (s)": seconds(m.get("total_retrieval_ms")),
                "Generation (s)": seconds(m.get("answer_generation_ms")),
                "Total (s)": seconds(m.get("total_response_ms")),
                "Context chunks": m.get("llm_context_chunks"),
                "Cited sources": m.get("cited_sources"),
                "Answer tokens": m.get("answer_total_tokens"),
                "Quote-verified claims": m.get("verified_claims"),
            })
    return rows


def render_session_performance():
    st.subheader("Session performance")
    rows = all_session_rows()
    if not rows:
        st.info("Ask a question in AI Chatbot to collect performance measurements.")
        return
    frame = pd.DataFrame(rows)
    for column in ("Retrieval (s)", "Generation (s)", "Total (s)", "Context chunks",
                   "Cited sources", "Answer tokens", "Quote-verified claims"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    c1, c2, c3 = st.columns(3)
    c1.metric("Questions", len([t for t in st.session_state.rag_history if t.get("result")]), border=True)
    c2.metric("Generated mode results", len(rows), border=True)
    c3.metric("Average response time", f"{frame['Total (s)'].mean():.2f} s", border=True)
    grouped = frame.groupby("Mode", sort=False).agg(
        Responses=("Status", "size"),
        Mean_Retrieval_s=("Retrieval (s)", "mean"),
        Mean_Generation_s=("Generation (s)", "mean"),
        Mean_Total_s=("Total (s)", "mean"),
        Mean_Context_Chunks=("Context chunks", "mean"),
        Mean_Cited_Sources=("Cited sources", "mean"),
        Mean_Answer_Tokens=("Answer tokens", "mean"),
    ).reset_index().round(3)
    st.dataframe(grouped, width="stretch", hide_index=True)
    st.bar_chart(grouped, x="Mode", y=["Mean_Retrieval_s", "Mean_Generation_s"],
                 stack=False, color=["#4386BC", "#27875D"])
    st.caption("Mean latency by mode in this session. Compare-mode rows reuse the same backend "
               "retrieval measurements. Differences in question, corpus and settings can affect results.")
    st.subheader("Question-level measurements")
    st.dataframe(frame, width="stretch", hide_index=True)
    # Formula-like user questions must stay text if a CSV is opened in Excel.
    export_frame = frame.copy()
    export_frame["Question"] = export_frame["Question"].map(
        lambda value: "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
    )
    st.download_button(
        "Download performance CSV", data=export_frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="tnau_session_performance.csv", mime="text/csv",
        key="export_performance", on_click="ignore",
    )
    st.caption("Formal answer quality evaluation (with reference answers) is separate from these session metrics.")


# STEP 6 - User-friendly errors. Do not print credentials or provider payloads.
def friendly_error(exc):
    kind = type(exc).__name__
    if kind in {"AuthenticationError", "AuthError"}:
        return "Authentication failed. Verify the relevant OpenAI or Neo4j credentials in your .env file."
    if kind == "RateLimitError":
        return "OpenAI rate limit or quota reached. Check your API usage and retry later."
    if kind in {"ServiceUnavailable", "SessionExpired", "DriverError"}:
        return "Neo4j is unavailable. Resume the AuraDB instance if paused and check the connection."
    if kind in {"APITimeoutError", "APIConnectionError", "TimeoutError"}:
        return "A service request timed out or could not connect. Check your internet connection and retry."
    if kind in {"FileNotFoundError", "ModuleNotFoundError"}:
        return "A required project file or package is missing. Check the previous phase scripts and installed packages."
    if kind in {"ValueError", "RuntimeError"}:
        # Our previous modules raise these for graph version/configuration errors.
        # Censor key-like strings and never expose raw tracebacks in the UI.
        text = re.sub(r"(?i)sk-[a-z0-9_\-]+", "[redacted]", str(exc))
        text = re.sub(r"(?i)(password|api[_ -]?key)\s*[:=]\s*\S+",
                      r"\1=[redacted]", text)
        return f"Request stopped: {text[:350]}"
    return f"Request failed ({kind}). Check the enabled services and the previous phase terminal tests."


# STEP 7 - Main chat workflow. Each explicit submission triggers exactly
# one call to the Phase 10 orchestrator; widgets only rerender saved answers.
st.title("TNAU Scheme Assistant")
st.caption("Ask about agricultural scheme benefits, subsidies, eligibility and implementing officials.")
st.caption("TNAU portal information may be historical. Verify current benefits and eligibility with the relevant department.")

if view == "Session Performance":
    render_session_performance()
else:
    if not st.session_state.rag_history:
        with st.container(border=True):
            st.markdown("**What would you like to know about agricultural schemes?**")
            st.markdown("- What subsidies are available for paddy farmers?\n"
                        "- List the Central Government schemes.\n"
                        "- Whom should farmers contact for scheme benefits?\n"
                        "- நெல் விவசாயிகளுக்கு என்ன மானியங்கள் உள்ளன?")
    st.caption("Each question is retrieved independently. Chat history is kept for this session; "
               "please avoid entering Aadhaar, bank details or other sensitive information.")

    for turn in st.session_state.rag_history:
        render_turn(turn)

    question = st.chat_input(
        "Ask about agricultural schemes…", key="question",
        max_chars=2000, disabled=mode is None,
    )

    if question is not None and question.strip() and mode is not None:
        question = question.strip()
        settings = {
            "region": region, "language": language, "vector_top_k": vector_top_k,
            "graph_top_k": graph_top_k, "context_top_k": context_top_k,
            "max_context_tokens": context_tokens, "max_output_tokens": output_tokens,
            "use_llm": use_llm, "min_score": min_score, "rrf_k": int(rrf_k),
            "vector_weight": float(vector_weight), "graph_weight": float(graph_weight),
        }
        turn = {
            "id": uuid4().hex, "submitted_utc": utc_now(), "question": question,
            "mode": mode, "settings": settings, "result": None, "error": None,
        }
        with st.chat_message("user"):
            st.markdown(escape_md(question))
        with st.chat_message("assistant", avatar="🌾"):
            message = ("Retrieving both sources and generating comparison answers…"
                       if mode == "compare" else "Retrieving evidence and generating the answer…")
            with st.spinner(message):
                try:
                    # Create per-request resources; close the Neo4j driver at
                    # the end. A disabled retriever is never initialized.
                    with RAGChatbot() as chatbot:
                        turn["result"] = chatbot.ask(question, mode=mode, **settings)
                except Exception as exc:
                    turn["error"] = friendly_error(exc)
        st.session_state.rag_history.append(turn)
        # Keep the session bounded without writing user data to a server-side file.
        st.session_state.rag_history = st.session_state.rag_history[-HISTORY_LIMIT:]
        st.rerun()
