import logging
import re
import uuid
from typing import Any, Dict, List, Optional


logger = logging.getLogger("jobshield.pipeline")

_GROQ_KEY_RE = re.compile(r"gsk_[A-Za-z0-9_-]{10,}")
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{8,}")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{7,}\d)(?!\w)")


def generate_request_id() -> str:
    """Generates a short unique request identifier for trace correlation."""
    return uuid.uuid4().hex[:12]


def redact_sensitive_text(text: str, max_len: int = 200) -> str:
    """
    Redacts API keys, bearer tokens, emails, and phone numbers from telemetry/log
    strings and truncates output so full resumes or PII are never logged.
    """
    cleaned = str(text or "")
    cleaned = _GROQ_KEY_RE.sub("[REDACTED_KEY]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "..."
    return cleaned


def extract_provider_token_usage(response: Any) -> Dict[str, Any]:
    """
    Extracts provider-reported token usage when available. Never fabricates or
    guesses token counts when the provider omits usage metadata.
    """
    empty = {
        "available": False,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    if response is None:
        return empty

    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        total = usage_meta.get("total_tokens")
        prompt = usage_meta.get("input_tokens", usage_meta.get("prompt_tokens"))
        completion = usage_meta.get(
            "output_tokens", usage_meta.get("completion_tokens")
        )
        if isinstance(total, int):
            return {
                "available": True,
                "prompt_tokens": prompt if isinstance(prompt, int) else None,
                "completion_tokens": (
                    completion if isinstance(completion, int) else None
                ),
                "total_tokens": total,
            }

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or {}
        if isinstance(token_usage, dict) and isinstance(
            token_usage.get("total_tokens"), int
        ):
            prompt = token_usage.get("prompt_tokens")
            completion = token_usage.get("completion_tokens")
            return {
                "available": True,
                "prompt_tokens": prompt if isinstance(prompt, int) else None,
                "completion_tokens": (
                    completion if isinstance(completion, int) else None
                ),
                "total_tokens": token_usage["total_tokens"],
            }

    return empty


def record_node_execution(
    telemetry: Dict[str, Any],
    *,
    node: str,
    status: str,
    duration_ms: float,
    model: Optional[str] = None,
    token_usage: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Appends structured per-node execution telemetry without exposing PII."""
    updated = dict(telemetry)
    nodes: List[Dict[str, Any]] = list(updated.get("node_executions", []))

    entry: Dict[str, Any] = {
        "node": node,
        "status": status,
        "duration_ms": round(float(duration_ms), 2),
        "model": model or "deterministic",
    }
    if token_usage is not None:
        entry["token_usage_available"] = bool(token_usage.get("available"))
        entry["total_tokens"] = token_usage.get("total_tokens")
        if token_usage.get("available") and isinstance(
            token_usage.get("total_tokens"), int
        ):
            prev_tokens = updated.get("tokens")
            updated["tokens"] = (
                prev_tokens if isinstance(prev_tokens, int) else 0
            ) + token_usage["total_tokens"]
            if isinstance(token_usage.get("prompt_tokens"), int):
                prev_p = updated.get("prompt_tokens")
                updated["prompt_tokens"] = (
                    prev_p if isinstance(prev_p, int) else 0
                ) + token_usage["prompt_tokens"]
            if isinstance(token_usage.get("completion_tokens"), int):
                prev_c = updated.get("completion_tokens")
                updated["completion_tokens"] = (
                    prev_c if isinstance(prev_c, int) else 0
                ) + token_usage["completion_tokens"]
    if extra:
        entry.update(extra)

    nodes.append(entry)
    updated["node_executions"] = nodes

    if model:
        models = list(updated.get("models_used", []))
        if model not in models:
            models.append(model)
        updated["models_used"] = models

    return updated


def finalize_pipeline_telemetry(
    telemetry: Dict[str, Any],
    *,
    request_id: str,
    routing_decisions: List[str],
    retry_count: int,
    errors: List[str],
) -> Dict[str, Any]:
    """Finalizes pipeline telemetry with honest token and free-tier reporting."""
    final = dict(telemetry)
    node_execs = list(final.get("node_executions", []))
    total_duration_ms = round(
        sum(float(n.get("duration_ms", 0.0)) for n in node_execs), 2
    )
    executed_count = sum(
        1 for n in node_execs if n.get("status") not in {"skipped"}
    )

    llm_nodes = [n for n in node_execs if n.get("model") not in {None, "deterministic"}]
    reported_llm_nodes = [n for n in llm_nodes if n.get("token_usage_available")]
    if not llm_nodes:
        token_status = "not_applicable"
    elif len(reported_llm_nodes) == len(llm_nodes):
        token_status = "reported"
    elif reported_llm_nodes:
        token_status = "partial"
    else:
        token_status = "unavailable"

    sanitized_errors = [redact_sensitive_text(err) for err in errors]

    final["request_id"] = request_id
    final["total_duration_ms"] = total_duration_ms
    final["agent_execution_count"] = executed_count
    final["routing_decisions"] = list(routing_decisions)
    final["retry_count"] = int(retry_count)
    final["failure_count"] = len(sanitized_errors)
    final["failure_details"] = sanitized_errors
    final["token_usage_status"] = token_status
    if token_status == "unavailable":
        final["tokens"] = None
    final["billing_tier"] = "Groq Free Tier"
    final["cost_display"] = "Free Tier ($0.00)"
    final["est_cost_usd"] = 0.0

    logger.info(
        "jobshield_run request_id=%s executed_nodes=%s duration_ms=%.2f tokens=%s token_status=%s retries=%d failures=%d",
        request_id,
        executed_count,
        total_duration_ms,
        final.get("tokens"),
        token_status,
        retry_count,
        len(sanitized_errors),
    )

    return final
