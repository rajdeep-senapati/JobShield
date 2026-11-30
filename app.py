import logging
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from resume.parser import extract_resume_text
from resume.cleaner import clean_resume_text
from analysis.analyzer import analyze_risk
from agent_pipeline import build_initial_state, build_jobshield_graph


class _IgnoreThirdPartyWatcherNoise(logging.Filter):
    """Suppress harmless Streamlit watcher warnings for optional transformers/torch submodules."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not (
            "Examining the path of transformers." in msg
            or "Examining the path of torch." in msg
        )


logging.getLogger("streamlit.watcher.local_sources_watcher").addFilter(
    _IgnoreThirdPartyWatcherNoise()
)

# --------------------------------------------------
# SETUP
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error(
        "GROQ_API_KEY is missing. Configure it in your environment or app secrets."
    )
    st.stop()

client = Groq(api_key=api_key)

st.set_page_config(
    page_title="JobShield",
    page_icon="🛡️",
    layout="wide",
)


# --------------------------------------------------
# CACHED MULTI-AGENT RUNNER (Zero-Cost Repeat Runs)
# --------------------------------------------------


@st.cache_data(show_spinner=False)
def run_cached_agent_pipeline(
    resume_text: str,
    job_text: str,
    company_name: str,
    risk_result: dict,
    _api_key: str,
) -> dict:
    graph = build_jobshield_graph(_api_key)
    initial_state = build_initial_state(
        resume_text=resume_text,
        job_text=job_text,
        company_name=company_name,
        risk_result=risk_result or {},
    )
    return graph.invoke(initial_state)


# --------------------------------------------------
# CUSTOM UI
# --------------------------------------------------

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }

        .hero {
            padding: 1.5rem 0 1rem 0;
        }

        .hero-title {
            font-size: 2.6rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .hero-subtitle {
            font-size: 1.15rem;
            opacity: 0.75;
            margin-bottom: 0.5rem;
        }

        .flow {
            font-size: 0.95rem;
            font-weight: 600;
            opacity: 0.8;
        }

        .section-title {
            font-size: 1.45rem;
            font-weight: 700;
            margin-top: 1rem;
            margin-bottom: 0.8rem;
        }

        .score-label {
            font-size: 0.85rem;
            font-weight: 600;
            opacity: 0.7;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .score-value {
            font-size: 2.4rem;
            font-weight: 700;
            margin-top: -0.2rem;
        }

        .evidence {
            font-size: 0.9rem;
            opacity: 0.75;
            margin-top: -0.2rem;
        }

        .empty-state {
            padding: 0.8rem 1rem;
            border-radius: 0.5rem;
            background: rgba(128, 128, 128, 0.08);
            opacity: 0.75;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "resume_text": None,
    "job_text": None,
    "company_name": "",
    "risk_result": None,
    "reasoning": None,
    "agent_state": None,
    "risk_confirmed": False,
    "analysis_started": False,
    "risk_analysis_enabled": False,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">🛡️ JobShield</div>
        <div class="hero-subtitle">
            Agentic Job Verification & Hybrid-RAG Career Copilot
        </div>
        <div class="flow">
            Conditional Web Verify → Hybrid RAG (BM25 + Dense RRF) → Match → Evidence Validator → Conditional Critic
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# INPUTS
# --------------------------------------------------

st.subheader("📄 Resume & Job")

col_in1, col_in2 = st.columns([2, 1])

with col_in1:
    uploaded_resume = st.file_uploader(
        "Upload your resume",
        type=["pdf", "docx"],
    )

with col_in2:
    company_name = st.text_input(
        "🏢 Company Name (for live web check)",
        placeholder="e.g., Stripe, Acme Corp...",
    )

job_text = st.text_area(
    "💼 Paste Job Description",
    height=260,
    placeholder="Paste the complete job description here...",
)

risk_enabled = st.toggle(
    "🛡️ Enable Risk & Web Verification",
    value=True,
    help="Disable this if you have already verified the job and want faster analysis.",
)


# --------------------------------------------------
# ANALYZE BUTTON
# --------------------------------------------------

if st.button(
    "🔍 Analyze Job",
    width="stretch",
    type="primary",
):
    # Reset previous analysis
    st.session_state.resume_text = None
    st.session_state.job_text = None
    st.session_state.company_name = company_name
    st.session_state.risk_result = None
    st.session_state.reasoning = None
    st.session_state.agent_state = None
    st.session_state.risk_confirmed = False
    st.session_state.analysis_started = False
    st.session_state.risk_analysis_enabled = risk_enabled

    # Validate inputs
    if not uploaded_resume:
        st.warning("Please upload your resume first.")
        st.stop()

    if not job_text.strip():
        st.warning("Please paste a job description first.")
        st.stop()

    st.session_state.job_text = job_text

    # --------------------------------------------------
    # RESUME + RISK ANALYSIS
    # --------------------------------------------------

    with st.status(
        "🔄 Preparing analysis...",
        expanded=True,
    ) as status:
        st.write("📄 Processing resume...")

        suffix = os.path.splitext(uploaded_resume.name)[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:
            temp_file.write(uploaded_resume.getbuffer())
            resume_path = temp_file.name

        try:
            resume_text = extract_resume_text(resume_path)
            cleaned_resume_text = clean_resume_text(resume_text)
            st.session_state.resume_text = cleaned_resume_text
        finally:
            if os.path.exists(resume_path):
                os.remove(resume_path)

        if risk_enabled:
            st.write("🛡️ Running heuristic job safety scan...")
            risk_result = analyze_risk(
                job_text,
                client,
            )
            st.session_state.risk_result = risk_result

            status.update(
                label="🛡️ Risk analysis complete",
                state="complete",
                expanded=False,
            )
        else:
            st.session_state.risk_result = {"risk_analysis_enabled": False}

            status.update(
                label="⏭️ Risk analysis skipped",
                state="complete",
                expanded=False,
            )

    st.session_state.analysis_started = True
    st.rerun()


# --------------------------------------------------
# STOP IF NO ANALYSIS
# --------------------------------------------------

if not st.session_state.analysis_started:
    st.stop()


# --------------------------------------------------
# LOAD SESSION DATA
# --------------------------------------------------

resume_text = st.session_state.resume_text
saved_job_text = st.session_state.job_text
saved_company = st.session_state.company_name
risk_result = st.session_state.risk_result


# --------------------------------------------------
# HIGH-RISK GATE
# --------------------------------------------------

if (
    st.session_state.risk_analysis_enabled
    and risk_result
    and risk_result.get("requires_confirmation", False)
    and not st.session_state.risk_confirmed
):
    st.divider()
    st.header("🛡️ Job Safety Check")

    risk_score = risk_result["risk_score"]
    st.error(f"⚠️ High Risk Signal Score: {risk_score}/100")

    for explanation in risk_result.get("explanations", []):
        st.warning(explanation)

    st.warning("Review these signals before continuing.")

    if st.button(
        "Continue to Job Matching",
        key="continue_risk",
        type="primary",
        width="stretch",
    ):
        st.session_state.risk_confirmed = True
        st.rerun()

    st.stop()


# --------------------------------------------------
# LANGGRAPH MULTI-AGENT + HYBRID RAG PIPELINE
# --------------------------------------------------

if st.session_state.reasoning is None and resume_text and saved_job_text:
    with st.status(
        "🤖 Executing Conditional LangGraph & Hybrid RAG Pipeline...",
        expanded=True,
    ) as status:
        if saved_company and saved_company.strip():
            st.write(
                f"🌐 Company Check: Searching public snippets for '{saved_company.strip()}'..."
            )
        else:
            st.write(
                "⏭️ Company Check: Skipped (no company name supplied)."
            )
        st.write(
            "🔎 Hybrid RAG Matcher: Retrieving resume chunks (BM25 + Dense/TF-IDF RRF) & generating structured match..."
        )
        st.write(
            "🧪 Evidence Validator: Running deterministic grounding checks (critic runs only if review is required; cannot guarantee zero hallucinations)..."
        )

        agent_state = run_cached_agent_pipeline(
            resume_text,
            saved_job_text,
            saved_company,
            risk_result,
            api_key,
        )

        st.session_state.agent_state = agent_state
        st.session_state.reasoning = agent_state["reasoning"]

        for trace_step in agent_state.get("agent_trace", []):
            st.markdown(trace_step)

        routing_list = agent_state.get("routing_decisions", [])
        if routing_list:
            st.caption("Executed route: " + " → ".join(routing_list))

        status.update(
            label=(
                "⚠️ Analysis Complete (with fallback/warnings)"
                if agent_state.get("errors")
                or agent_state.get("insufficient_evidence_warning")
                else "✅ Conditional Multi-Agent Analysis Complete!"
            ),
            state="complete",
            expanded=False,
        )


# --------------------------------------------------
# GET REASONING & TELEMETRY
# --------------------------------------------------

reasoning = st.session_state.reasoning
agent_state = st.session_state.agent_state or {}
telemetry = agent_state.get("telemetry", {})

if reasoning is None:
    st.stop()


# --------------------------------------------------
# TELEMETRY & AGENT EXECUTION TRACE BANNER
# --------------------------------------------------

st.divider()

t_col1, t_col2, t_col3, t_col4 = st.columns(4)
tokens_val = telemetry.get("tokens")
token_status = telemetry.get("token_usage_status", "unavailable")
tokens_display = (
    f"{tokens_val:,}"
    if isinstance(tokens_val, int)
    else "Unavailable"
)
t_col1.metric(
    "Provider Tokens",
    tokens_display,
    help=f"Token reporting status: {token_status}. Only provider-reported counts are displayed.",
)
t_col2.metric("Hybrid RAG Context Saved", f"{telemetry.get('token_savings_pct', 0)}%")
t_col3.metric("Retrieval Mode", telemetry.get("retrieval_mode", "hybrid"))
t_col4.metric("Usage Tier", telemetry.get("cost_display", "Free Tier ($0.00)"))

with st.expander("⚙️ View LangGraph Agent Execution Trace & Retrieved RAG Chunks"):
    req_id = telemetry.get("request_id") or agent_state.get("request_id", "")
    st.caption(
        f"Request ID: `{req_id}` · Total Latency: `{telemetry.get('total_duration_ms', 0)} ms` · "
        f"Retrieval: `{telemetry.get('retrieval_duration_ms', 0)} ms` · "
        f"Chunks: `{telemetry.get('retrieved_chunk_count', 0)}` · "
        f"Retries: `{telemetry.get('retry_count', 0)}` · "
        f"Failures: `{telemetry.get('failure_count', 0)}`"
    )
    for step in agent_state.get("agent_trace", []):
        st.markdown(step)

    if agent_state.get("routing_decisions"):
        st.caption(
            "Routing: " + " → ".join(agent_state.get("routing_decisions", []))
        )

    if agent_state.get("web_verification"):
        st.markdown("**Live Web Verification Summary:**")
        st.info(agent_state["web_verification"])
        web_details = agent_state.get("web_verification_details") or {}
        web_sources = web_details.get("sources") or []
        if web_sources:
            st.markdown("**Retrieved Web Sources:**")
            for src in web_sources:
                title = src.get("source_title") or "Source"
                url = src.get("source_url") or ""
                snippet = src.get("evidence_snippet") or ""
                status = src.get("verification_status", "retrieved")
                link_part = f"[{title}]({url})" if url else title
                st.markdown(f"- {link_part} (`{status}`): {snippet}")

    chunk_records = agent_state.get("retrieved_chunk_records", [])
    chunks = agent_state.get("retrieved_chunks", [])
    if chunk_records:
        st.markdown(
            f"**Top {len(chunk_records)} Resume Chunks Retrieved:**"
        )
        for rec in chunk_records:
            cid = rec.get("chunk_id", "chunk")
            sec = rec.get("section", "General")
            method = rec.get("retrieval_method", "hybrid")
            st.caption(f"`{cid}` · Section: {sec} · Method: {method}")
            st.code(rec.get("text", ""), language="text")
    elif chunks:
        st.markdown(
            f"**Top {len(chunks)} Resume Chunks Retrieved:**"
        )
        for idx, chunk in enumerate(chunks, 1):
            st.code(chunk, language="text")


# --------------------------------------------------
# RISK ANALYSIS
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-title">🛡️ Job Risk Analysis</div>',
    unsafe_allow_html=True,
)

if st.session_state.risk_analysis_enabled:
    risk_score = risk_result.get("risk_score", 0)
    col1, col2 = st.columns([1, 3])

    with col1:
        st.markdown(
            '<div class="score-label">Risk Score</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="score-value">{risk_score}/100</div>',
            unsafe_allow_html=True,
        )

    with col2:
        st.progress(risk_score / 100)
        st.caption("Risk signal score based on heuristic indicators & live web check.")

    explanations = risk_result.get("explanations", [])

    if explanations:
        for explanation in explanations:
            st.warning(f"• {explanation}")
    else:
        st.success("✓ No significant risk signals were detected.")
else:
    st.info("Risk analysis was disabled for this analysis.")


# --------------------------------------------------
# JOB MATCH
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-title">🎯 Job Match</div>',
    unsafe_allow_html=True,
)

match_score = reasoning.get("match_score", 0)
col1, col2 = st.columns([1, 3])

with col1:
    st.markdown(
        '<div class="score-label">Match Score</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="score-value">{match_score}/100</div>',
        unsafe_allow_html=True,
    )

with col2:
    st.progress(match_score / 100)
    st.caption(
        "Based only on legitimate job requirements and retrieved resume evidence."
    )

st.info(
    reasoning.get(
        "match_summary",
        "No match summary was generated.",
    )
)

insufficient_warning = (
    agent_state.get("insufficient_evidence_warning")
    or reasoning.get("insufficient_evidence_warning")
)
if insufficient_warning:
    st.warning(f"⚠️ **Evidence Warning:** {insufficient_warning}")

validation_warnings = [
    w
    for w in reasoning.get("validation_warnings", [])
    if w and w != insufficient_warning
]
if validation_warnings and not insufficient_warning:
    st.warning(
        "⚠️ **Evidence Validation Notices:** " + "; ".join(validation_warnings[:3])
    )


# --------------------------------------------------
# STRENGTHS
# --------------------------------------------------

with st.expander(
    "💪 Strengths",
    expanded=True,
):
    strengths = reasoning.get("strengths", [])

    if strengths:
        for item in strengths:
            st.markdown(f"**✓ {item['point']}**")
            ev_text = item.get("supporting_evidence") or item.get("evidence", "")
            meta_parts = []
            if item.get("chunk_id"):
                meta_parts.append(f"Source: `{item['chunk_id']}`")
            if item.get("validation_status"):
                meta_parts.append(f"Status: `{item['validation_status']}`")
            if item.get("evidence_confidence"):
                meta_parts.append(f"Confidence: `{item['evidence_confidence']}`")
            if meta_parts:
                st.caption(" · ".join(meta_parts))
            st.markdown(
                f'<div class="evidence">{ev_text}</div>',
                unsafe_allow_html=True,
            )
            st.divider()
    else:
        st.markdown(
            '<div class="empty-state">'
            "No direct strengths were identified for this role."
            "</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# GAPS
# --------------------------------------------------

with st.expander(
    "⚠️ Gaps",
    expanded=True,
):
    gaps = reasoning.get("gaps", [])

    if gaps:
        for item in gaps:
            st.markdown(f"**⚠ {item['point']}**")
            st.markdown(
                f'<div class="evidence">'
                f'Job requirement: {item["job_requirement"]}'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.divider()
    else:
        st.markdown(
            '<div class="empty-state">'
            "No significant legitimate gaps were identified."
            "</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# WHY THIS MATCHES
# --------------------------------------------------

with st.expander("🔎 Why This Matches"):
    matches = reasoning.get("why_this_matches", [])

    if matches:
        for item in matches:
            st.markdown(f"• {item}")
    else:
        st.markdown(
            '<div class="empty-state">'
            "No direct requirement-to-resume connections were identified."
            "</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# RESUME IMPROVEMENTS
# --------------------------------------------------

with st.expander("📄 Grounded Resume Improvements", expanded=True):
    recommendations = reasoning.get("recommendations", [])
    improvements = reasoning.get("resume_improvements", [])

    if recommendations:
        for rec in recommendations:
            if isinstance(rec, dict):
                st.markdown(f"• **{rec.get('recommendation', '')}**")
                details = []
                if rec.get("chunk_id"):
                    details.append(f"Chunk: `{rec['chunk_id']}`")
                if rec.get("validation_status"):
                    details.append(f"Status: `{rec['validation_status']}`")
                if rec.get("evidence_confidence"):
                    details.append(f"Confidence: `{rec['evidence_confidence']}`")
                if rec.get("related_job_requirement"):
                    details.append(f"Requirement: {rec['related_job_requirement']}")
                if details:
                    st.caption(" · ".join(details))
                if rec.get("supporting_evidence"):
                    st.markdown(
                        f'<div class="evidence">Evidence: {rec["supporting_evidence"]}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(f"• {rec}")
    elif improvements:
        for item in improvements:
            st.markdown(f"• {item}")
    else:
        st.markdown(
            '<div class="empty-state">'
            "No role-specific resume improvements were identified."
            "</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# THINGS TO CONSIDER
# --------------------------------------------------

with st.expander("💡 Things to Consider"):
    considerations = reasoning.get("things_to_consider", [])

    if considerations:
        for item in considerations:
            st.markdown(f"• {item}")
    else:
        st.markdown(
            '<div class="empty-state">'
            "No additional considerations were identified."
            "</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(f"Reasoning engine: {reasoning.get('_model', 'Unknown')}")
st.caption(
    "JobShield provides decision support based on retrieved resume chunks, optional public web snippets, and the supplied job description. "
    "Deterministic evidence validation reduces unsupported claims but cannot guarantee zero hallucinations."
)
