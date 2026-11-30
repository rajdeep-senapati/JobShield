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
from ui.theme import inject_neo_brutalism_theme
from ui.components import (
    render_bullet_card,
    render_capability_cards,
    render_empty_state,
    render_gap_card,
    render_hero,
    render_notice_card,
    render_recommendation_card,
    render_score_panel,
    render_section_header,
    render_strength_card,
    render_telemetry_cards,
)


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

st.set_page_config(
    page_title="JobShield",
    page_icon="🛡️",
    layout="wide",
)

inject_neo_brutalism_theme()

if not api_key:
    render_hero()
    render_notice_card(
        "Missing GROQ_API_KEY",
        "GROQ_API_KEY is missing. Configure it in your .env file or Streamlit app secrets to enable analysis.",
        accent="pink",
        badge="config required",
    )
    st.stop()

client = Groq(api_key=api_key)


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
# HEADER & LANDING OVERVIEW
# --------------------------------------------------

render_hero()

if not st.session_state.analysis_started:
    render_capability_cards()

st.divider()


# --------------------------------------------------
# INPUTS
# --------------------------------------------------

render_section_header("📄 Resume & Job Input", "Step 1", "yellow")

col_in1, col_in2 = st.columns([2, 1])

with col_in1:
    uploaded_resume = st.file_uploader(
        "Upload your resume (PDF or DOCX)",
        type=["pdf", "docx"],
    )

with col_in2:
    company_name = st.text_input(
        "🏢 Company Name (optional web check)",
        placeholder="e.g., Stripe, Acme Corp...",
    )

job_text = st.text_area(
    "💼 Paste Job Description",
    height=240,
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
        render_notice_card(
            "Resume Required",
            "Upload a PDF or DOCX resume before starting analysis.",
            accent="pink",
            badge="missing input",
        )
        st.stop()

    if not job_text.strip():
        render_notice_card(
            "Job Description Required",
            "Paste the target job description before starting analysis.",
            accent="pink",
            badge="missing input",
        )
        st.stop()

    st.session_state.job_text = job_text

    # --------------------------------------------------
    # RESUME + RISK ANALYSIS
    # --------------------------------------------------

    with st.status(
        "🔄 Preparing analysis...",
        expanded=True,
    ) as status:
        st.write("📄 Extracting and cleaning resume text...")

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
            st.write("🛡️ Running heuristic & LLM job safety scan...")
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
    render_section_header("🛡️ Job Safety Confirmation Gate", "Action Required", "pink")

    risk_score = risk_result["risk_score"]
    render_score_panel(
        label="Risk Signal Score",
        score=risk_score,
        caption="High-risk recruitment signals were detected. Review every item below before continuing to resume matching.",
        accent="pink",
        badge_text="HIGH RISK GATE",
        badge_tone="pink",
    )

    for explanation in risk_result.get("explanations", []):
        render_notice_card("Detected Risk Signal", explanation, accent="pink", badge="warning")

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
render_section_header("📊 Pipeline Telemetry", "Live Trace", "purple")
render_telemetry_cards(telemetry)

with st.expander("⚙️ View LangGraph Agent Execution Trace, Web Check & Retrieved RAG Chunks"):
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
        web_details = agent_state.get("web_verification_details") or {}
        web_status = web_details.get("verification_status", "skipped")
        render_notice_card(
            "Company Web Verification Summary",
            agent_state["web_verification"],
            accent="purple" if web_status == "sources_found" else "yellow",
            badge=web_status,
        )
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
        st.markdown(f"**Top {len(chunk_records)} Resume Chunks Retrieved:**")
        for rec in chunk_records:
            cid = rec.get("chunk_id", "chunk")
            sec = rec.get("section", "General")
            method = rec.get("retrieval_method", "hybrid")
            st.caption(f"`{cid}` · Section: {sec} · Method: {method}")
            st.code(rec.get("text", ""), language="text")
    elif chunks:
        st.markdown(f"**Top {len(chunks)} Resume Chunks Retrieved:**")
        for chunk in chunks:
            st.code(chunk, language="text")


# --------------------------------------------------
# RISK ANALYSIS
# --------------------------------------------------

st.divider()
render_section_header("🛡️ Job Risk Analysis", "Safety Signals", "pink")

if st.session_state.risk_analysis_enabled:
    risk_score = int(risk_result.get("risk_score", 0))
    risk_level = str(risk_result.get("risk_level", "low")).upper()
    if risk_score >= 70:
        r_accent, r_tone = "pink", "pink"
    elif risk_score >= 30:
        r_accent, r_tone = "yellow", "yellow"
    else:
        r_accent, r_tone = "green", "green"

    render_score_panel(
        label="Risk Signal Score",
        score=risk_score,
        caption="Signal-detection indicator based on heuristic and LLM screening—not a scam probability.",
        accent=r_accent,
        badge_text=f"{risk_level} RISK",
        badge_tone=r_tone,
    )

    explanations = risk_result.get("explanations", [])
    if explanations:
        for explanation in explanations:
            render_notice_card("Detected Signal", explanation, accent=r_accent, badge=risk_level.lower())
    else:
        render_notice_card(
            "No Significant Risk Signals",
            "No obvious upfront-payment, OTP, or sensitive-ID red flags were detected in this posting.",
            accent="green",
            badge="low",
        )
else:
    render_notice_card(
        "Risk Analysis Skipped",
        "Risk & web verification toggle was disabled for this run.",
        accent="yellow",
        badge="skipped",
    )


# --------------------------------------------------
# JOB MATCH & EVIDENCE GROUNDING
# --------------------------------------------------

st.divider()
evidence_status = str(reasoning.get("evidence_status", "unverified"))
if evidence_status == "verified":
    m_accent, m_tone = "green", "green"
elif evidence_status == "partially_verified":
    m_accent, m_tone = "yellow", "yellow"
else:
    m_accent, m_tone = "pink", "pink"

render_section_header("🎯 Job Match & Evidence Grounding", evidence_status, m_tone)

match_score = int(reasoning.get("match_score", 0))
render_score_panel(
    label="ATS & Role Fit Score",
    score=match_score,
    caption="Computed strictly from legitimate job requirements and retrieved resume chunks.",
    accent=m_accent,
    badge_text=evidence_status.replace("_", " ").upper(),
    badge_tone=m_tone,
)

render_notice_card(
    "Executive Match Summary",
    reasoning.get("match_summary", "No match summary was generated."),
    accent=m_accent,
    badge=evidence_status,
)

insufficient_warning = (
    agent_state.get("insufficient_evidence_warning")
    or reasoning.get("insufficient_evidence_warning")
)
if insufficient_warning:
    render_notice_card(
        "Insufficient Evidence Warning",
        insufficient_warning,
        accent="pink",
        badge="insufficient_evidence",
    )

validation_warnings = [
    w
    for w in reasoning.get("validation_warnings", [])
    if w and w != insufficient_warning
]
if validation_warnings and not insufficient_warning:
    render_notice_card(
        "Suspicious or Unverified Claim Notices",
        "; ".join(validation_warnings[:4]),
        accent="pink",
        badge="needs review",
    )


# --------------------------------------------------
# DETAILED REPORT SECTIONS
# --------------------------------------------------

with st.expander("💪 Strengths", expanded=True):
    strengths = reasoning.get("strengths", [])
    if strengths:
        for item in strengths:
            render_strength_card(item)
    else:
        render_empty_state("No direct strengths were identified for this role.")

with st.expander("⚠️ Gaps", expanded=True):
    gaps = reasoning.get("gaps", [])
    if gaps:
        for item in gaps:
            render_gap_card(item)
    else:
        render_empty_state("No significant legitimate gaps were identified.")

with st.expander("🔎 Why This Matches"):
    matches = reasoning.get("why_this_matches", [])
    if matches:
        for item in matches:
            render_bullet_card(str(item), accent="purple")
    else:
        render_empty_state("No direct requirement-to-resume connections were identified.")

with st.expander("📄 Grounded Resume Improvements", expanded=True):
    recommendations = reasoning.get("recommendations", [])
    improvements = reasoning.get("resume_improvements", [])
    if recommendations:
        for rec in recommendations:
            render_recommendation_card(rec)
    elif improvements:
        for item in improvements:
            render_bullet_card(str(item), accent="purple")
    else:
        render_empty_state("No role-specific resume improvements were identified.")

with st.expander("💡 Things to Consider"):
    considerations = reasoning.get("things_to_consider", [])
    if considerations:
        for item in considerations:
            render_bullet_card(str(item), accent="yellow")
    else:
        render_empty_state("No additional considerations were identified.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(f"Reasoning engine: {reasoning.get('_model', 'Unknown')}")
st.caption(
    "JobShield provides decision support based on retrieved resume chunks, optional public web snippets, and the supplied job description. "
    "Deterministic evidence validation reduces unsupported claims but cannot guarantee zero hallucinations."
)
