import html
import re
from typing import Any, Dict
import streamlit as st


ACCENT_COLORS = {
    "yellow": "#FFD426",
    "pink": "#FF5C8D",
    "green": "#22C55E",
    "purple": "#7C5CFF",
    "amber": "#F59E0B",
    "paper": "#FAF8F3",
}


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _html(markup: str) -> None:
    """Renders compact single-line HTML so Streamlit's Markdown parser never treats indentation as code."""
    # Collapse all whitespace and newlines first
    clean = re.sub(r"\s+", " ", markup).strip()
    compact = re.sub(r">\s+<", "><", clean)
    st.markdown(compact, unsafe_allow_html=True)


def _status_badge_class(status: str) -> str:
    norm = (status or "").lower()
    if norm in {"verified", "passed", "low", "sources_found", "retrieved"}:
        return "nb-badge nb-badge-green"
    if norm in {"partially_verified", "needs_critic_review", "medium", "skipped"}:
        return "nb-badge nb-badge-yellow"
    if norm in {"unverified", "insufficient_evidence", "high", "could_not_verify", "error"}:
        return "nb-badge nb-badge-pink"
    return "nb-badge nb-badge-white"


def render_hero() -> None:
    _html(
        """
        <div class="nb-topbar">
            <div class="nb-brand-pill">
                <span>🛡️ JobShield</span>
                <span class="nb-badge nb-badge-purple">v3.0</span>
            </div>
            <div class="nb-topbar-pills">
                <span class="nb-badge nb-badge-white">Conditional LangGraph</span>
                <span class="nb-badge nb-badge-green">Hybrid RAG</span>
                <span class="nb-badge nb-badge-yellow">Groq Free Tier</span>
            </div>
        </div>
        <div class="nb-hero">
            <h1 class="nb-hero-title">Verify the role.<br>Ground every claim.</h1>
            <p class="nb-hero-subtitle">
                Screen job postings for scam risk signals, check company references when supplied,
                and evaluate resume fit strictly from retrieved resume chunks.
            </p>
            <div class="nb-pipeline-strip">
                <span class="nb-step-chip"><span class="nb-dot" style="background:#FF5C8D;"></span>Risk Gate</span>
                <span class="nb-step-chip"><span class="nb-dot" style="background:#7C5CFF;"></span>Conditional Web Check</span>
                <span class="nb-step-chip"><span class="nb-dot" style="background:#22C55E;"></span>Hybrid RAG Match</span>
                <span class="nb-step-chip"><span class="nb-dot" style="background:#FFD426;"></span>Evidence Validator</span>
                <span class="nb-step-chip"><span class="nb-dot" style="background:#FF5C8D;"></span>Conditional Critic</span>
            </div>
        </div>
        """
    )


def render_capability_cards() -> None:
    cards = [
        ("pink", "🛡️", "Step 1", "Safety Scan", "Flags upfront fees, OTP requests, and urgent scam patterns before matching."),
        ("purple", "🌐", "Optional", "Company Check", "Searches public snippets when a company name is entered; skips otherwise."),
        ("green", "🔎", "Retrieval", "Hybrid RAG", "Ranks section-aware resume chunks with BM25, embeddings, and RRF."),
        ("yellow", "🧪", "Guardrail", "Claim Grounding", "Verifies chunk IDs and numeric claims; invokes critic only when needed."),
    ]
    blocks = []
    for accent, icon, tag, title, desc in cards:
        color = ACCENT_COLORS[accent]
        blocks.append(
            f"""
            <div class="nb-folder-wrap">
                <div class="nb-folder-tab" style="background:{color};"></div>
                <div class="nb-folder-card">
                    <div class="nb-card-row">
                        <div class="nb-icon-box" style="background:{color};">{icon}</div>
                        <div>
                            <div class="nb-card-meta">{_esc(tag)}</div>
                            <div class="nb-card-title">{_esc(title)}</div>
                        </div>
                    </div>
                    <div class="nb-card-body" style="margin-top:0.65rem;">{_esc(desc)}</div>
                </div>
            </div>
            """
        )
    _html(f'<div class="nb-grid-4">{"".join(blocks)}</div>')


def render_section_header(title: str, badge_text: str = "", badge_tone: str = "white") -> None:
    badge_html = (
        f'<span class="nb-badge nb-badge-{badge_tone}">{_esc(badge_text)}</span>'
        if badge_text
        else ""
    )
    _html(
        f"""
        <div class="nb-section-head">
            <h2 class="nb-section-title">{_esc(title)}</h2>
            {badge_html}
        </div>
        """
    )


def render_telemetry_cards(telemetry: Dict[str, Any]) -> None:
    tokens_val = telemetry.get("tokens")
    token_status = str(telemetry.get("token_usage_status", "unavailable"))
    tokens_display = f"{tokens_val:,}" if isinstance(tokens_val, int) else "Unavailable"
    savings_display = f"{telemetry.get('token_savings_pct', 0)}%"
    retrieval_mode = str(telemetry.get("retrieval_mode", "hybrid"))
    usage_tier = str(telemetry.get("cost_display", "Free Tier ($0.00)"))

    cards = [
        ("purple", "🔢", f"Status: {token_status}", "Provider Tokens", tokens_display),
        ("green", "⚡", "Prompt Compression", "Context Saved", savings_display),
        ("pink", "🔎", "Active Strategy", "Retrieval Mode", retrieval_mode),
        ("yellow", "💳", "Groq Inference", "Usage Tier", usage_tier),
    ]
    blocks = []
    for accent, icon, meta, label, value in cards:
        color = ACCENT_COLORS[accent]
        blocks.append(
            f"""
            <div class="nb-folder-wrap">
                <div class="nb-folder-tab" style="background:{color};"></div>
                <div class="nb-folder-card">
                    <div class="nb-card-row">
                        <div class="nb-icon-box" style="background:{color};">{icon}</div>
                        <div style="min-width:0;">
                            <div class="nb-card-meta">{_esc(meta)}</div>
                            <div class="nb-card-title">{_esc(label)}</div>
                            <div class="nb-card-value" style="font-size:1.15rem; word-break:break-word;">{_esc(value)}</div>
                        </div>
                    </div>
                </div>
            </div>
            """
        )
    _html(f'<div class="nb-grid-4">{"".join(blocks)}</div>')


def render_score_panel(
    *,
    label: str,
    score: int,
    caption: str,
    accent: str,
    badge_text: str,
    badge_tone: str,
) -> None:
    clamped = max(0, min(100, int(score)))
    fill_color = ACCENT_COLORS.get(accent, ACCENT_COLORS["yellow"])
    _html(
        f"""
        <div class="nb-folder-wrap">
            <div class="nb-folder-tab" style="background:{fill_color};"></div>
            <div class="nb-folder-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div>
                        <div class="nb-card-meta">{_esc(label)}</div>
                        <div class="nb-card-value" style="font-size:2.4rem;">{clamped}/100</div>
                    </div>
                    <span class="nb-badge nb-badge-{badge_tone}">{_esc(badge_text)}</span>
                </div>
                <div class="nb-score-bar-track">
                    <div class="nb-score-bar-fill" style="width:{clamped}%; background:{fill_color};"></div>
                </div>
                <div class="nb-card-body" style="color:#4A4A44; font-size:0.9rem; font-weight:500;">{_esc(caption)}</div>
            </div>
        </div>
        """
    )


def render_notice_card(title: str, body: str, accent: str = "yellow", badge: str = "") -> None:
    color = ACCENT_COLORS.get(accent, ACCENT_COLORS["yellow"])
    badge_html = (
        f'<span class="{_status_badge_class(badge)}">{_esc(badge)}</span>'
        if badge
        else ""
    )
    _html(
        f"""
        <div class="nb-item-card" style="border-left: 8px solid {color};">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.35rem;">
                <div class="nb-card-title" style="margin:0; font-size:1.05rem;">{_esc(title)}</div>
                {badge_html}
            </div>
            <div class="nb-card-body">{_esc(body)}</div>
        </div>
        """
    )


def render_strength_card(item: Dict[str, Any]) -> None:
    point = item.get("point", "")
    ev_text = item.get("supporting_evidence") or item.get("evidence", "")
    chunk_id = item.get("chunk_id", "")
    status = item.get("validation_status", "")
    confidence = item.get("evidence_confidence", "")

    pills = []
    if chunk_id:
        pills.append(f'<span class="nb-mono-pill">chunk: {_esc(chunk_id)}</span>')
    if status:
        pills.append(f'<span class="{_status_badge_class(status)}">{_esc(status)}</span>')
    if confidence:
        pills.append(f'<span class="nb-mono-pill">confidence: {_esc(confidence)}</span>')

    _html(
        f"""
        <div class="nb-item-card" style="border-left: 8px solid #22C55E;">
            <div class="nb-card-title" style="color:#0F0F0F;">✓ {_esc(point)}</div>
            <div class="nb-pill-row">{''.join(pills)}</div>
            <div class="nb-evidence-quote">{_esc(ev_text)}</div>
        </div>
        """
    )


def render_gap_card(item: Dict[str, Any]) -> None:
    point = item.get("point", "")
    req = item.get("related_job_requirement") or item.get("job_requirement", "")
    _html(
        f"""
        <div class="nb-item-card" style="border-left: 8px solid #FF5C8D;">
            <div class="nb-card-title" style="color:#0F0F0F;">⚠ {_esc(point)}</div>
            <div class="nb-evidence-quote"><strong>Job requirement:</strong> {_esc(req)}</div>
        </div>
        """
    )


def render_recommendation_card(rec: Any) -> None:
    if not isinstance(rec, dict):
        render_bullet_card(str(rec), accent="purple")
        return

    text = rec.get("recommendation", "")
    chunk_id = rec.get("chunk_id", "")
    status = rec.get("validation_status", "")
    confidence = rec.get("evidence_confidence", "")
    req = rec.get("related_job_requirement", "")
    evidence = rec.get("supporting_evidence", "")

    pills = []
    if chunk_id:
        pills.append(f'<span class="nb-mono-pill">chunk: {_esc(chunk_id)}</span>')
    if status:
        pills.append(f'<span class="{_status_badge_class(status)}">{_esc(status)}</span>')
    if confidence:
        pills.append(f'<span class="nb-mono-pill">confidence: {_esc(confidence)}</span>')
    if req:
        pills.append(f'<span class="nb-mono-pill">req: {_esc(req)}</span>')

    evidence_html = (
        f'<div class="nb-evidence-quote"><strong>Resume evidence:</strong> {_esc(evidence)}</div>'
        if evidence
        else ""
    )

    _html(
        f"""
        <div class="nb-item-card" style="border-left: 8px solid #7C5CFF;">
            <div class="nb-card-title" style="color:#0F0F0F;">{_esc(text)}</div>
            <div class="nb-pill-row">{''.join(pills)}</div>
            {evidence_html}
        </div>
        """
    )


def render_bullet_card(text: str, accent: str = "purple") -> None:
    color = ACCENT_COLORS.get(accent, ACCENT_COLORS["purple"])
    _html(
        f"""
        <div class="nb-item-card" style="border-left: 8px solid {color};">
            <div class="nb-card-body">{_esc(text)}</div>
        </div>
        """
    )


def render_empty_state(message: str) -> None:
    _html(
        f"""
        <div class="nb-empty-state">
            <span style="font-size:1.1rem; margin-right:0.4rem;">ℹ️</span>
            <span>{_esc(message)}</span>
        </div>
        """
    )
