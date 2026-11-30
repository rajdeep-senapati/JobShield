import json
import time
from typing import Any, Dict, List, Optional, TypedDict

import requests
from ddgs import DDGS
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from analysis.analyzer import _filter_reasoning
from matching.evidence import validate_evidence
from matching.observability import (
    extract_provider_token_usage,
    finalize_pipeline_telemetry,
    generate_request_id,
    record_node_execution,
    redact_sensitive_text,
)
from matching.retriever import RetrievalResult, RetrieverConfig, retrieve_resume_chunks
from matching.schemas import (
    EvidenceValidationResult,
    GapItem,
    ReasoningOutput,
    RecommendationItem,
    RetrievedChunk,
    StrengthItem,
    WebSource,
    WebVerificationResult,
    normalize_reasoning_dict,
)


# --------------------------------------------------
# DYNAMIC GROQ MODEL RESOLVER (Zero Deprecation Breakage)
# --------------------------------------------------


def resolve_groq_models(api_key: str) -> tuple[str, str]:
    """Fetches active chat models from Groq API so deprecated model IDs never break the app."""
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5,
        )
        available = {
            m["id"]
            for m in resp.json().get("data", [])
            if not any(
                x in m["id"].lower() for x in ["whisper", "guard", "tts", "orpheus"]
            )
        }
    except Exception:
        available = set()

    fast_candidates = [
        "openai/gpt-oss-20b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "qwen/qwen3-32b",
        "llama-3.3-70b-versatile",
    ]
    smart_candidates = [
        "openai/gpt-oss-120b",
        "qwen/qwen3-32b",
        "openai/gpt-oss-20b",
    ]

    fast_model = next(
        (m for m in fast_candidates if m in available),
        next(iter(available), "openai/gpt-oss-20b"),
    )
    smart_model = next(
        (m for m in smart_candidates if m in available),
        next(iter(available), "openai/gpt-oss-120b"),
    )
    return fast_model, smart_model


# --------------------------------------------------
# LANGGRAPH SHARED STATE & DEFAULTS
# --------------------------------------------------


class JobShieldState(TypedDict, total=False):
    request_id: str
    resume_text: str
    job_text: str
    company_name: str
    risk_result: Dict[str, Any]
    web_verification: str
    web_verification_details: Dict[str, Any]
    retrieved_chunks: List[str]
    retrieved_chunk_records: List[Dict[str, Any]]
    reasoning: Dict[str, Any]
    evidence_validation: Dict[str, Any]
    insufficient_evidence_warning: str
    routing_decisions: List[str]
    retry_count: int
    max_retries: int
    errors: List[str]
    agent_trace: List[str]
    telemetry: Dict[str, Any]


def build_initial_state(
    resume_text: str,
    job_text: str,
    company_name: str = "",
    risk_result: Optional[Dict[str, Any]] = None,
    max_retries: int = 2,
) -> JobShieldState:
    """Creates a safe initial JobShieldState with explicit defaults."""
    return {
        "request_id": generate_request_id(),
        "resume_text": resume_text or "",
        "job_text": job_text or "",
        "company_name": company_name or "",
        "risk_result": risk_result or {},
        "web_verification": "",
        "web_verification_details": {},
        "retrieved_chunks": [],
        "retrieved_chunk_records": [],
        "reasoning": {},
        "evidence_validation": {},
        "insufficient_evidence_warning": "",
        "routing_decisions": [],
        "retry_count": 0,
        "max_retries": max(0, int(max_retries)),
        "errors": [],
        "agent_trace": [],
        "telemetry": {},
    }


def _default_web_verification(company: str = "") -> tuple[str, Dict[str, Any]]:
    if not company:
        summary = "No company name provided; external web verification skipped."
        details = WebVerificationResult(
            company_name="",
            verification_status="skipped",
            summary=summary,
            sources=[],
        ).model_dump()
        return summary, details

    summary = f"Could not verify '{company}' from public search results."
    details = WebVerificationResult(
        company_name=company,
        verification_status="could_not_verify",
        summary=summary,
        sources=[],
    ).model_dump()
    return summary, details


# --------------------------------------------------
# DETERMINISTIC ROUTING FUNCTIONS
# --------------------------------------------------


def route_company_verification(state: JobShieldState) -> str:
    """Route to web_verifier only when a non-empty company name is provided."""
    company = str(state.get("company_name") or "").strip()
    if company:
        return "web_verifier"
    return "hybrid_rag_matcher"


def route_after_evidence_validation(state: JobShieldState) -> str:
    """Route to critic_refiner only when evidence is sufficient and review is needed."""
    validation = state.get("evidence_validation") or {}
    if not validation.get("is_sufficient", False):
        return "finalize_report"
    if validation.get("requires_critic_review", False):
        return "critic_refiner"
    return "finalize_report"


# --------------------------------------------------
# HYBRID RAG RETRIEVER (BM25 + Dense / TF-IDF RRF)
# --------------------------------------------------


def hybrid_retrieve_chunks(
    resume_text: str,
    query: str,
    top_k: int = 5,
    config: Optional[RetrieverConfig] = None,
    return_metadata: bool = False,
) -> List[Any]:
    """Retrieves top-k resume chunks (texts or metadata dicts with chunk_id) using Hybrid RAG."""
    cfg = (
        config.model_copy(update={"top_k": top_k})
        if config
        else RetrieverConfig(top_k=top_k)
    )
    result = retrieve_resume_chunks(resume_text, query, config=cfg)
    if return_metadata:
        return [chunk.model_dump() for chunk in result.chunks]
    return [chunk.text for chunk in result.chunks]


# --------------------------------------------------
# INTERNAL HELPERS
# --------------------------------------------------


class _CriticOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    match_summary: Optional[str] = None
    strengths: Optional[List[StrengthItem]] = None
    why_this_matches: Optional[List[str]] = None
    recommendations: Optional[List[RecommendationItem]] = None


def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
    if not raw_text or not raw_text.strip():
        raise ValueError("Model returned an empty response.")
    start = raw_text.find("{")
    if start == -1:
        raise ValueError("Model output did not contain a JSON object.")
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(raw_text[start:])
    if not isinstance(obj, dict):
        raise ValueError("Decoded JSON value is not an object.")
    return obj


def _safe_error_message(exc: Exception) -> str:
    return redact_sensitive_text(f"{type(exc).__name__}: {exc}", max_len=180)


def _invoke_structured_with_usage(
    llm_client: Any, schema_cls: Any, prompt: str
) -> tuple[Any, Dict[str, Any]]:
    """
    Invokes with_structured_output, requesting raw AIMessage when supported so
    real provider token usage can be extracted without fabrication.
    Falls back gracefully to json_mode invocation when Groq tool validation fails.
    """
    try:
        runnable = llm_client.with_structured_output(schema_cls, include_raw=True)
        out = runnable.invoke(prompt)
        if isinstance(out, dict) and "parsed" in out:
            if out.get("parsing_error"):
                raise ValueError(str(out["parsing_error"]))
            usage = extract_provider_token_usage(out.get("raw"))
            return out["parsed"], usage
        return out, extract_provider_token_usage(out)
    except TypeError:
        runnable = llm_client.with_structured_output(schema_cls)
        out = runnable.invoke(prompt)
        return out, extract_provider_token_usage(out)
    except Exception as exc:
        try:
            if hasattr(llm_client, "bind"):
                json_llm = llm_client.bind(response_format={"type": "json_object"})
                res = json_llm.invoke(prompt)
            else:
                res = llm_client.invoke(prompt)
            usage = extract_provider_token_usage(res)
            raw_text = getattr(res, "content", res)
            parsed = _extract_json_dict(str(raw_text))
            return schema_cls.model_validate(parsed), usage
        except Exception:
            raise exc


# --------------------------------------------------
# BUILD MULTI-AGENT GRAPH
# --------------------------------------------------


def build_jobshield_graph(
    api_key: str,
    *,
    fast_llm: Any = None,
    smart_llm: Any = None,
    max_retries: int = 2,
    retriever_config: Optional[RetrieverConfig] = None,
):
    if not (api_key and str(api_key).strip()) and (
        fast_llm is None or smart_llm is None
    ):
        raise ValueError(
            "GROQ_API_KEY is required to build the JobShield LangGraph pipeline."
        )

    if fast_llm is None or smart_llm is None:
        fast_model_id, smart_model_id = resolve_groq_models(api_key)
        if fast_llm is None:
            fast_llm = ChatGroq(
                api_key=api_key, model=fast_model_id, temperature=0.1
            )
        if smart_llm is None:
            smart_llm = ChatGroq(
                api_key=api_key, model=smart_model_id, temperature=0.15
            )
    else:
        fast_model_id = getattr(
            fast_llm, "model_name", getattr(fast_llm, "model", "custom-fast")
        )
        smart_model_id = getattr(
            smart_llm, "model_name", getattr(smart_llm, "model", "custom-smart")
        )

    # NODE 1: Conditional Live Web Verification Agent
    def web_verifier_node(state: JobShieldState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        request_id = state.get("request_id") or generate_request_id()
        trace = list(state.get("agent_trace", []))
        telemetry = dict(state.get("telemetry", {}))
        routing = list(state.get("routing_decisions", []))
        errors = list(state.get("errors", []))
        company = str(state.get("company_name") or "").strip()

        routing.append("company_verification:executed")

        if not company:
            summary, details = _default_web_verification("")
            dur_ms = (time.perf_counter() - t0) * 1000.0
            telemetry = record_node_execution(
                telemetry,
                node="web_verifier",
                status="skipped",
                duration_ms=dur_ms,
                model="deterministic",
            )
            trace.append(
                f"⏭️ **Agent 1 — Web Verifier** (skipped: no company name provided) · `{dur_ms / 1000:.2f}s`"
            )
            return {
                "request_id": request_id,
                "web_verification": summary,
                "web_verification_details": details,
                "routing_decisions": routing,
                "agent_trace": trace,
                "telemetry": telemetry,
                "errors": errors,
            }

        sources: List[WebSource] = []
        search_error = ""
        try:
            results = DDGS().text(
                f"{company} company careers reviews legitimacy", max_results=3
            )
            for item in results or []:
                title = str(item.get("title") or "").strip()
                url = str(item.get("href") or item.get("url") or "").strip()
                body = str(item.get("body") or item.get("snippet") or "").strip()
                if title or body or url:
                    sources.append(
                        WebSource(
                            source_title=title or "Search Result",
                            source_url=url,
                            evidence_snippet=body,
                            verification_status="retrieved",
                        )
                    )
        except Exception as exc:
            search_error = _safe_error_message(exc)
            errors.append(f"web_verifier_search: {search_error}")

        if not sources:
            summary = (
                f"Could not verify '{company}' from public search results"
                + (
                    " (search unavailable)."
                    if search_error
                    else " (no matching sources found)."
                )
            )
            details = WebVerificationResult(
                company_name=company,
                verification_status="error" if search_error else "could_not_verify",
                summary=summary,
                sources=[],
            ).model_dump()
            dur_ms = (time.perf_counter() - t0) * 1000.0
            telemetry = record_node_execution(
                telemetry,
                node="web_verifier",
                status="error" if search_error else "could_not_verify",
                duration_ms=dur_ms,
                model="deterministic",
                extra={"sources_found": 0},
            )
            trace.append(
                f"⚠️ **Agent 1 — Web Verifier** (no verifiable web sources found) · `{dur_ms / 1000:.2f}s`"
            )
            return {
                "request_id": request_id,
                "web_verification": summary,
                "web_verification_details": details,
                "routing_decisions": routing,
                "agent_trace": trace,
                "telemetry": telemetry,
                "errors": errors,
            }

        evidence_lines = [
            f"- Title: {s.source_title} | URL: {s.source_url or 'N/A'} | Snippet: {s.evidence_snippet}"
            for s in sources
        ]
        prompt = (
            "Summarize the public web search snippets below in 2 concise sentences alongside the heuristic risk score "
            f"({state.get('risk_result', {}).get('risk_score', 0)}/100). "
            "Do NOT claim independent certification of employer legitimacy—describe only what the retrieved snippets show.\n"
            f"Company: {company}\nWeb Snippets:\n"
            + "\n".join(evidence_lines)
            + f"\nJD Snippet:\n{str(state.get('job_text') or '')[:800]}"
        )

        summary_text = ""
        usage = extract_provider_token_usage(None)
        node_status = "executed"
        try:
            res = fast_llm.invoke(prompt)
            summary_text = str(getattr(res, "content", res) or "").strip()
            usage = extract_provider_token_usage(res)
        except Exception as exc:
            node_status = "fallback"
            errors.append(f"web_verifier_llm: {_safe_error_message(exc)}")
            summary_text = (
                f"Retrieved {len(sources)} public search snippet(s) for '{company}', "
                "but LLM summarization failed; inspect raw sources below."
            )

        details = WebVerificationResult(
            company_name=company,
            verification_status="sources_found",
            summary=summary_text,
            sources=sources,
        ).model_dump()

        dur_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = record_node_execution(
            telemetry,
            node="web_verifier",
            status=node_status,
            duration_ms=dur_ms,
            model=fast_model_id,
            token_usage=usage,
            extra={"sources_found": len(sources)},
        )
        trace.append(
            f"✅ **Agent 1 — Web Verifier** (`{fast_model_id}` + {len(sources)} web source(s)) · `{dur_ms / 1000:.2f}s`"
        )

        return {
            "request_id": request_id,
            "web_verification": summary_text,
            "web_verification_details": details,
            "routing_decisions": routing,
            "agent_trace": trace,
            "telemetry": telemetry,
            "errors": errors,
        }

    # NODE 2: Hybrid RAG Retriever + Grounded ATS Matcher Agent
    def hybrid_rag_matcher_node(state: JobShieldState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        request_id = state.get("request_id") or generate_request_id()
        trace = list(state.get("agent_trace", []))
        telemetry = dict(state.get("telemetry", {}))
        routing = list(state.get("routing_decisions", []))
        errors = list(state.get("errors", []))
        retry_count = int(state.get("retry_count", 0))
        node_max_retries = int(state.get("max_retries", max_retries))

        web_verification = state.get("web_verification") or ""
        web_details = state.get("web_verification_details") or {}
        if not web_verification:
            web_verification, web_details = _default_web_verification(
                str(state.get("company_name") or "").strip()
            )
            if "company_verification:executed" not in routing:
                routing.append("company_verification:skipped")
                telemetry = record_node_execution(
                    telemetry,
                    node="web_verifier",
                    status="skipped",
                    duration_ms=0.0,
                    model="deterministic",
                )
                trace.append(
                    "⏭️ **Agent 1 — Web Verifier** (skipped: no company name supplied)"
                )

        resume_text = str(state.get("resume_text") or "")
        job_text = str(state.get("job_text") or "")

        ret_cfg = retriever_config or RetrieverConfig(top_k=5)
        retrieval_res: RetrievalResult = retrieve_resume_chunks(
            resume_text, job_text, config=ret_cfg
        )
        retrieval_duration_ms = retrieval_res.duration_ms
        chunk_records = [c.model_dump() for c in retrieval_res.chunks]
        retrieved = [c.text for c in retrieval_res.chunks]

        telemetry["retrieval_mode"] = retrieval_res.mode
        telemetry["dense_retrieval_used"] = retrieval_res.dense_used
        telemetry["dense_fallback_used"] = retrieval_res.fallback_used
        if retrieval_res.fallback_reason:
            telemetry["dense_fallback_reason"] = redact_sensitive_text(
                retrieval_res.fallback_reason
            )
        telemetry["retrieval_duration_ms"] = retrieval_duration_ms
        telemetry["retrieved_chunk_count"] = len(chunk_records)

        if not chunk_records:
            warning = (
                "No usable resume chunks could be retrieved from the uploaded resume; "
                "skipping LLM matching to prevent ungrounded suggestions."
            )
            empty_reasoning = ReasoningOutput(
                match_score=0,
                match_summary=warning,
                strengths=[],
                gaps=[],
                why_this_matches=[],
                recommendations=[],
                resume_improvements=[],
                things_to_consider=[
                    "Upload a text-readable PDF or DOCX resume with clear sections."
                ],
                evidence_status="insufficient_evidence",
                insufficient_evidence_warning=warning,
            ).model_dump()
            empty_reasoning["_model"] = "LangGraph (skipped: no chunks)"
            telemetry["token_savings_pct"] = 0
            dur_ms = (time.perf_counter() - t0) * 1000.0
            telemetry = record_node_execution(
                telemetry,
                node="hybrid_rag_matcher",
                status="skipped_no_chunks",
                duration_ms=dur_ms,
                model="deterministic",
                extra={"retrieved_chunks": 0},
            )
            trace.append(
                f"⚠️ **Agent 2 — Hybrid RAG Matcher** (0 chunks retrieved; bypassed LLM) · `{dur_ms / 1000:.2f}s`"
            )
            return {
                "request_id": request_id,
                "web_verification": web_verification,
                "web_verification_details": web_details,
                "retrieved_chunks": [],
                "retrieved_chunk_records": [],
                "reasoning": empty_reasoning,
                "routing_decisions": routing,
                "retry_count": retry_count,
                "max_retries": node_max_retries,
                "errors": errors,
                "agent_trace": trace,
                "telemetry": telemetry,
            }

        formatted_chunks = [
            f"[{rec['chunk_id']}] ({rec['section']}): {rec['text']}"
            for rec in chunk_records
        ]
        grounded_context = "\n\n---\n\n".join(formatted_chunks)
        raw_context_len = sum(len(rec["text"]) for rec in chunk_records)
        saved_pct = max(
            0,
            int((1 - raw_context_len / max(len(resume_text), 1)) * 100),
        )

        prompt = (
            "You are an expert ATS & Technical Hiring Evaluator. Evaluate the candidate STRICTLY using "
            "the retrieved resume chunks below—do NOT invent skills, tools, experience, or metrics.\n\n"
            "Return a JSON object with the following fields:\n"
            "- match_score: integer from 0 to 100 representing ATS & role fit\n"
            "- match_summary: 2-3 sentence executive summary of candidate fit\n"
            "- strengths: list of objects, each with 'point' (the strength), 'chunk_id' (e.g. chunk_001), 'supporting_evidence' (exact quote from chunk), 'related_job_requirement', 'evidence_confidence' ('high'|'medium'|'low'), and 'validation_status' ('verified'|'partially_verified')\n"
            "- gaps: list of objects, each with 'point' (missing requirement), 'job_requirement', and 'supporting_evidence'\n"
            "- why_this_matches: list of strings explaining alignment\n"
            "- recommendations: list of objects, each with 'recommendation' (improvement action), 'chunk_id', 'supporting_evidence', and 'related_job_requirement'\n"
            "- resume_improvements: list of recommendation strings\n"
            "- things_to_consider: list of advisory strings\n"
            "- evidence_status: 'verified' | 'partially_verified' | 'unverified'\n\n"
            f"### Live Web & Risk Context:\n{web_verification}\n\n"
            f"### Top Retrieved Resume Chunks:\n{grounded_context}\n\n"
            f"### Target Job Description:\n{job_text[:2500]}"
        )

        structured_res: Optional[ReasoningOutput] = None
        used_model_label = smart_model_id
        matcher_usage = extract_provider_token_usage(None)
        candidate_llms = [(smart_model_id, smart_llm), (fast_model_id, fast_llm)]
        attempts = 0
        max_attempts = 1 + max(0, node_max_retries)

        while structured_res is None and attempts < max_attempts:
            model_name, llm_client = candidate_llms[
                min(attempts, len(candidate_llms) - 1)
            ]
            if attempts > 0:
                retry_count += 1
            attempts += 1
            used_model_label = model_name
            try:
                raw_out, usage = _invoke_structured_with_usage(
                    llm_client, ReasoningOutput, prompt
                )
                matcher_usage = usage
                if isinstance(raw_out, ReasoningOutput):
                    structured_res = raw_out
                elif isinstance(raw_out, dict):
                    structured_res = ReasoningOutput.model_validate(raw_out)
                else:
                    parsed = _extract_json_dict(
                        str(getattr(raw_out, "content", raw_out))
                    )
                    structured_res = ReasoningOutput.model_validate(parsed)
            except Exception as exc:
                errors.append(
                    f"matcher_attempt_{attempts} ({model_name}): {_safe_error_message(exc)}"
                )
                try:
                    if hasattr(llm_client, "bind"):
                        json_llm = llm_client.bind(response_format={"type": "json_object"})
                        plain_res = json_llm.invoke(prompt)
                    else:
                        plain_res = llm_client.invoke(prompt)
                    matcher_usage = extract_provider_token_usage(plain_res)
                    parsed = _extract_json_dict(
                        str(getattr(plain_res, "content", plain_res))
                    )
                    structured_res = ReasoningOutput.model_validate(parsed)
                except Exception as inner_exc:
                    errors.append(
                        f"matcher_json_fallback_{attempts} ({model_name}): {_safe_error_message(inner_exc)}"
                    )

        if structured_res is None:
            node_status = "failed"
            warning = (
                "The matching model failed to return valid structured output after retries; "
                "returning a safe fallback report."
            )
            reasoning_dict = ReasoningOutput(
                match_score=0,
                match_summary=warning,
                strengths=[],
                gaps=[],
                why_this_matches=[],
                recommendations=[],
                resume_improvements=[],
                things_to_consider=[
                    "Retry the analysis or verify API model availability."
                ],
                evidence_status="unverified",
                insufficient_evidence_warning=warning,
            ).model_dump()
            reasoning_dict["_model"] = (
                f"LangGraph (fallback: {used_model_label} failed)"
            )
        else:
            node_status = "executed" if attempts == 1 else "fallback"
            reasoning_dict = _filter_reasoning(structured_res.model_dump())
            reasoning_dict = normalize_reasoning_dict(reasoning_dict)
            reasoning_dict["_model"] = (
                f"LangGraph ({fast_model_id} + {used_model_label})"
            )

        telemetry["token_savings_pct"] = saved_pct
        dur_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = record_node_execution(
            telemetry,
            node="hybrid_rag_matcher",
            status=node_status,
            duration_ms=dur_ms,
            model=used_model_label,
            token_usage=matcher_usage,
            extra={
                "retrieved_chunks": len(chunk_records),
                "retrieval_duration_ms": retrieval_duration_ms,
                "retrieval_mode": retrieval_res.mode,
            },
        )

        trace.append(
            f"✅ **Agent 2 — Hybrid RAG Matcher** (`{used_model_label}`, `{len(chunk_records)}` chunks, `{saved_pct}%` context compression) · `{dur_ms / 1000:.2f}s`"
        )

        return {
            "request_id": request_id,
            "web_verification": web_verification,
            "web_verification_details": web_details,
            "retrieved_chunks": retrieved,
            "retrieved_chunk_records": chunk_records,
            "reasoning": reasoning_dict,
            "routing_decisions": routing,
            "retry_count": retry_count,
            "max_retries": node_max_retries,
            "errors": errors,
            "agent_trace": trace,
            "telemetry": telemetry,
        }

    # NODE 3: Deterministic Evidence Validator
    def evidence_validator_node(state: JobShieldState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("agent_trace", []))
        routing = list(state.get("routing_decisions", []))
        telemetry = dict(state.get("telemetry", {}))

        retrieved = state.get("retrieved_chunks") or []
        chunk_records = state.get("retrieved_chunk_records") or []
        job_text = str(state.get("job_text") or "")
        reasoning = dict(state.get("reasoning") or {})

        validated_reasoning, validation = validate_evidence(
            reasoning=reasoning,
            retrieved_chunks=retrieved,
            job_text=job_text,
            chunk_records=chunk_records,
        )

        # If matcher itself failed and returned a fallback report, do not clear its warning or invoke critic
        matcher_failed = any(
            n.get("node") == "hybrid_rag_matcher" and n.get("status") == "failed"
            for n in telemetry.get("node_executions", [])
        )
        if matcher_failed:
            validation.requires_critic_review = False
            if reasoning.get("insufficient_evidence_warning"):
                validation.insufficient_evidence_warning = reasoning[
                    "insufficient_evidence_warning"
                ]
                validated_reasoning["insufficient_evidence_warning"] = reasoning[
                    "insufficient_evidence_warning"
                ]

        dur_ms = (time.perf_counter() - t0) * 1000.0
        if not validation.is_sufficient:
            routing.append("evidence_validation:insufficient_evidence->skip_critic")
            trace.append(
                f"⚠️ **Evidence Validator** (insufficient evidence: {validation.retrieved_chunk_count} chunks; critic skipped) · `{dur_ms / 1000:.2f}s`"
            )
        elif validation.requires_critic_review:
            routing.append("evidence_validation:needs_review->critic_refiner")
            trace.append(
                f"🔎 **Evidence Validator** (coverage `{validation.evidence_coverage:.0%}`, {len(validation.unsupported_claims)} issue(s) -> critic review) · `{dur_ms / 1000:.2f}s`"
            )
        else:
            routing.append("evidence_validation:passed->skip_critic")
            trace.append(
                f"✅ **Evidence Validator** (all claims grounded, coverage `{validation.evidence_coverage:.0%}`; critic skipped) · `{dur_ms / 1000:.2f}s`"
            )

        telemetry["evidence_coverage"] = validation.evidence_coverage
        telemetry["unsupported_claim_count"] = len(validation.unsupported_claims)
        telemetry = record_node_execution(
            telemetry,
            node="evidence_validator",
            status=validation.validation_status,
            duration_ms=dur_ms,
            model="deterministic",
            extra={
                "evidence_coverage": validation.evidence_coverage,
                "unsupported_claims": len(validation.unsupported_claims),
            },
        )

        return {
            "reasoning": validated_reasoning,
            "evidence_validation": validation.model_dump(),
            "insufficient_evidence_warning": validation.insufficient_evidence_warning,
            "routing_decisions": routing,
            "agent_trace": trace,
            "telemetry": telemetry,
        }

    # NODE 4: Conditional Grounding Critic (Preserves validated output on failure)
    def critic_refiner_node(state: JobShieldState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("agent_trace", []))
        telemetry = dict(state.get("telemetry", {}))
        routing = list(state.get("routing_decisions", []))
        errors = list(state.get("errors", []))
        original_reasoning = dict(state.get("reasoning") or {})
        original_validation = dict(state.get("evidence_validation") or {})

        chunk_records = state.get("retrieved_chunk_records") or []
        retrieved = state.get("retrieved_chunks") or []
        job_text = str(state.get("job_text") or "")

        formatted_chunks = [
            f"[{rec.get('chunk_id', f'chunk_{i:03d}')}]: {rec.get('text', '')}"
            for i, rec in enumerate(chunk_records, 1)
        ] or [f"[chunk_{i:03d}]: {c}" for i, c in enumerate(retrieved, 1)]
        grounded_context = "\n---\n".join(formatted_chunks)

        draft_recs = original_reasoning.get("recommendations") or [
            {"recommendation": item}
            for item in original_reasoning.get("resume_improvements", [])
        ]

        critic_prompt = (
            "You are a Grounding Critic. Return ONLY a valid JSON object. Review the draft match evaluation and correct ALL unsupported claims "
            "across match_summary, strengths, why_this_matches, and recommendations so every claim is grounded "
            "100% in the retrieved resume chunks below (zero fabricated tools, metrics, or numbers). "
            "Each strength and recommendation MUST reference a valid chunk_id, quote supporting_evidence from that chunk, "
            "and state the related_job_requirement.\n"
            'Return ONLY a valid JSON object matching {"match_summary": "...", "strengths": [...], '
            '"why_this_matches": ["..."], "recommendations": [{"recommendation": "...", '
            '"supporting_evidence": "...", "chunk_id": "chunk_001", "related_job_requirement": "..."}]} '
            "with no markdown tables, headings, or extra prose.\n\n"
            f"Validation Issues Found:\n{json.dumps(original_validation.get('unsupported_claims', []))}\n\n"
            f"Draft match_summary:\n{original_reasoning.get('match_summary', '')}\n\n"
            f"Draft strengths:\n{json.dumps(original_reasoning.get('strengths', []), indent=2)}\n\n"
            f"Draft why_this_matches:\n{json.dumps(original_reasoning.get('why_this_matches', []), indent=2)}\n\n"
            f"Draft Recommendations:\n{json.dumps(draft_recs, indent=2)}\n\n"
            f"Retrieved Resume Chunks:\n{grounded_context}"
        )

        try:
            critic_model_out: Optional[_CriticOutput] = None
            critic_usage = extract_provider_token_usage(None)
            try:
                raw_critic, critic_usage = _invoke_structured_with_usage(
                    fast_llm, _CriticOutput, critic_prompt
                )
                if isinstance(raw_critic, _CriticOutput):
                    critic_model_out = raw_critic
                elif isinstance(raw_critic, dict):
                    critic_model_out = _CriticOutput.model_validate(raw_critic)
            except Exception:
                if hasattr(fast_llm, "bind"):
                    json_llm = fast_llm.bind(response_format={"type": "json_object"})
                    res = json_llm.invoke(critic_prompt)
                else:
                    res = fast_llm.invoke(critic_prompt)
                critic_usage = extract_provider_token_usage(res)
                content = str(getattr(res, "content", res) or "").strip()
                parsed = _extract_json_dict(content)
                critic_model_out = _CriticOutput.model_validate(parsed)

            if critic_model_out is None or (
                critic_model_out.match_summary is None
                and critic_model_out.strengths is None
                and critic_model_out.why_this_matches is None
                and critic_model_out.recommendations is None
            ):
                raise ValueError("Critic returned invalid or empty structured output.")

            candidate_reasoning = dict(original_reasoning)
            if critic_model_out.match_summary is not None:
                candidate_reasoning["match_summary"] = critic_model_out.match_summary
            if critic_model_out.strengths is not None:
                candidate_reasoning["strengths"] = [
                    s.model_dump() for s in critic_model_out.strengths
                ]
            if critic_model_out.why_this_matches is not None:
                candidate_reasoning["why_this_matches"] = list(
                    critic_model_out.why_this_matches
                )
            if critic_model_out.recommendations is not None:
                candidate_reasoning["recommendations"] = [
                    r.model_dump() for r in critic_model_out.recommendations
                ]
                candidate_reasoning["resume_improvements"] = [
                    r.recommendation for r in critic_model_out.recommendations
                ]
            candidate_reasoning = _filter_reasoning(candidate_reasoning)

            revalidated_reasoning, revalidation = validate_evidence(
                reasoning=candidate_reasoning,
                retrieved_chunks=retrieved,
                job_text=job_text,
                chunk_records=chunk_records,
            )

            orig_coverage = float(original_validation.get("evidence_coverage", 0.0))
            dur_ms = (time.perf_counter() - t0) * 1000.0
            recs_after = revalidated_reasoning.get("recommendations", [])
            has_grounded_rec = (not recs_after) or any(
                r.get("validation_status") in {"verified", "partially_verified"}
                for r in recs_after
            )
            if (
                not revalidation.is_sufficient
                or len(revalidation.unsupported_claims) > 0
                or revalidation.evidence_coverage < orig_coverage
                or not has_grounded_rec
            ):
                routing.append("critic:rejected_unresolved_or_lower_grounding")
                telemetry = record_node_execution(
                    telemetry,
                    node="critic_refiner",
                    status="rejected_fallback",
                    duration_ms=dur_ms,
                    model=fast_model_id,
                    token_usage=critic_usage,
                    extra={"unresolved_claims": len(revalidation.unsupported_claims)},
                )
                trace.append(
                    f"⚠️ **Agent 3 — Grounding Critic** (critic output had unresolved/lower grounding; preserved validated matcher output) · `{dur_ms / 1000:.2f}s`"
                )
                return {
                    "reasoning": original_reasoning,
                    "evidence_validation": original_validation,
                    "routing_decisions": routing,
                    "agent_trace": trace,
                    "telemetry": telemetry,
                    "errors": errors,
                }

            routing.append("critic:executed")
            telemetry["evidence_coverage"] = revalidation.evidence_coverage
            telemetry["unsupported_claim_count"] = len(revalidation.unsupported_claims)
            telemetry = record_node_execution(
                telemetry,
                node="critic_refiner",
                status="executed",
                duration_ms=dur_ms,
                model=fast_model_id,
                token_usage=critic_usage,
            )
            trace.append(
                f"✅ **Agent 3 — Grounding Critic** (`{fast_model_id}` grounding review pass) · `{dur_ms / 1000:.2f}s`"
            )
            return {
                "reasoning": revalidated_reasoning,
                "evidence_validation": revalidation.model_dump(),
                "insufficient_evidence_warning": revalidation.insufficient_evidence_warning,
                "routing_decisions": routing,
                "agent_trace": trace,
                "telemetry": telemetry,
                "errors": errors,
            }

        except Exception as exc:
            dur_ms = (time.perf_counter() - t0) * 1000.0
            errors.append(f"critic_refiner: {_safe_error_message(exc)}")
            routing.append("critic:failed_preserved_matcher")
            telemetry = record_node_execution(
                telemetry,
                node="critic_refiner",
                status="failed_fallback",
                duration_ms=dur_ms,
                model=fast_model_id,
            )
            trace.append(
                f"⚠️ **Agent 3 — Grounding Critic** (failed cleanly; preserved validated matcher output) · `{dur_ms / 1000:.2f}s`"
            )
            return {
                "reasoning": original_reasoning,
                "evidence_validation": original_validation,
                "routing_decisions": routing,
                "agent_trace": trace,
                "telemetry": telemetry,
                "errors": errors,
            }

    # NODE 5: Deterministic Final Report Normalizer & Telemetry Finalizer
    def finalize_report_node(state: JobShieldState) -> Dict[str, Any]:
        request_id = state.get("request_id") or generate_request_id()
        web_verification = state.get("web_verification") or ""
        web_details = state.get("web_verification_details") or {}
        if not web_verification:
            web_verification, web_details = _default_web_verification(
                str(state.get("company_name") or "").strip()
            )

        reasoning = dict(state.get("reasoning") or {})
        if reasoning:
            reasoning = normalize_reasoning_dict(reasoning)

        validation = dict(state.get("evidence_validation") or {})
        warning = state.get("insufficient_evidence_warning") or validation.get(
            "insufficient_evidence_warning", ""
        )
        if warning and reasoning:
            reasoning["insufficient_evidence_warning"] = warning
            if not validation.get("is_sufficient", True):
                reasoning["evidence_status"] = "insufficient_evidence"

        routing = list(state.get("routing_decisions") or [])
        retry_count = int(state.get("retry_count", 0))
        errors = list(state.get("errors") or [])

        telemetry = finalize_pipeline_telemetry(
            state.get("telemetry") or {},
            request_id=request_id,
            routing_decisions=routing,
            retry_count=retry_count,
            errors=errors,
        )

        return {
            "request_id": request_id,
            "web_verification": web_verification,
            "web_verification_details": web_details,
            "retrieved_chunks": list(state.get("retrieved_chunks") or []),
            "retrieved_chunk_records": list(state.get("retrieved_chunk_records") or []),
            "reasoning": reasoning,
            "evidence_validation": validation,
            "insufficient_evidence_warning": warning,
            "routing_decisions": routing,
            "retry_count": retry_count,
            "max_retries": int(state.get("max_retries", max_retries)),
            "errors": errors,
            "agent_trace": list(state.get("agent_trace") or []),
            "telemetry": telemetry,
        }

    workflow = StateGraph(JobShieldState)
    workflow.add_node("web_verifier", web_verifier_node)
    workflow.add_node("hybrid_rag_matcher", hybrid_rag_matcher_node)
    workflow.add_node("evidence_validator", evidence_validator_node)
    workflow.add_node("critic_refiner", critic_refiner_node)
    workflow.add_node("finalize_report", finalize_report_node)

    workflow.add_conditional_edges(
        START,
        route_company_verification,
        {
            "web_verifier": "web_verifier",
            "hybrid_rag_matcher": "hybrid_rag_matcher",
        },
    )
    workflow.add_edge("web_verifier", "hybrid_rag_matcher")
    workflow.add_edge("hybrid_rag_matcher", "evidence_validator")
    workflow.add_conditional_edges(
        "evidence_validator",
        route_after_evidence_validation,
        {
            "critic_refiner": "critic_refiner",
            "finalize_report": "finalize_report",
        },
    )
    workflow.add_edge("critic_refiner", "finalize_report")
    workflow.add_edge("finalize_report", END)

    return workflow.compile()
