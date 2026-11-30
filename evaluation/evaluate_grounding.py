import json
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

from agent_pipeline import build_initial_state, build_jobshield_graph
from evaluation.evaluate_retrieval import DEFAULT_BENCHMARK_PATH, load_benchmark_cases
from evaluation.metrics import safe_mean
from matching.retriever import RetrieverConfig
from matching.schemas import ReasoningOutput


class _MockStructuredRunnable:
    def __init__(self, payload: Dict[str, Any], schema_cls: Any):
        self._payload = payload
        self._schema_cls = schema_cls

    def invoke(self, _prompt: str) -> Any:
        return self._schema_cls.model_validate(self._payload)


class _MockLLM:
    def __init__(
        self,
        model_name: str,
        matcher_payload: Dict[str, Any],
        critic_payload: Dict[str, Any] | None = None,
    ):
        self.model = model_name
        self._matcher_payload = matcher_payload
        self._critic_payload = critic_payload or {"recommendations": []}

    def with_structured_output(self, schema_cls: Any, **_kwargs) -> _MockStructuredRunnable:
        if schema_cls.__name__ == "ReasoningOutput":
            return _MockStructuredRunnable(self._matcher_payload, schema_cls)
        return _MockStructuredRunnable(self._critic_payload, schema_cls)

    def invoke(self, prompt: str) -> Any:
        class _Resp:
            def __init__(self, content: str):
                self.content = content
                self.usage_metadata = None
                self.response_metadata = {}

        if "public web search snippets" in prompt.lower():
            return _Resp(
                "Search snippets mention the company website; these excerpts do not independently verify legitimacy."
            )
        return _Resp(json.dumps(self._critic_payload))


class _MockDDGS:
    def text(self, query: str, max_results: int = 3) -> List[Dict[str, str]]:
        company = query.split(" company ")[0]
        return [
            {
                "title": f"{company} Official Careers",
                "href": f"https://example.com/{company.lower().replace(' ', '-')}",
                "body": f"Public careers listing for {company}.",
            }
        ][:max_results]


def evaluate_grounding_and_system(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    use_dense: bool = False,
) -> Dict[str, Any]:
    """
    Runs deterministic end-to-end grounding and system telemetry evaluation across
    the benchmark dataset using mocked LLM/web dependencies (no paid API calls).
    Verifies final outputs after critic execution and separates detection from correction.
    """
    cases = load_benchmark_cases(benchmark_path)
    per_case: List[Dict[str, Any]] = []

    coverages: List[float] = []
    final_unresolved_claim_rates: List[float] = []
    final_cases_with_unresolved = 0
    valid_outputs = 0
    missing_evidence_cases = 0
    missing_evidence_handled = 0

    unsupported_expected_cases = 0
    unsupported_detected_pre_critic = 0
    critic_correction_attempts = 0
    critic_corrected_fully = 0

    latencies_ms: List[float] = []
    agent_exec_counts: List[int] = []
    failures = 0
    reported_tokens_list: List[int] = []

    for case in cases:
        matcher_payload = case.get("mock_matcher_output", {})
        if "mock_critic_output" in case:
            grounded_critic = case["mock_critic_output"]
        elif case["id"] == "unsupported_numerical_claims":
            grounded_critic = {
                "recommendations": [
                    {
                        "recommendation": "Highlight Flask REST APIs backed by PostgreSQL built for student course registration.",
                        "supporting_evidence": "Built Flask REST APIs backed by PostgreSQL for student course registration.",
                        "chunk_id": "chunk_001",
                        "related_job_requirement": "REST APIs and PostgreSQL",
                    }
                ]
            }
        else:
            grounded_critic = {
                "recommendations": matcher_payload.get("recommendations", [])
            }

        fast_llm = _MockLLM("mock-fast-llm", matcher_payload, grounded_critic)
        smart_llm = _MockLLM("mock-smart-llm", matcher_payload, grounded_critic)

        graph = build_jobshield_graph(
            "mock-api-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            retriever_config=RetrieverConfig(top_k=5, use_dense=use_dense),
        )
        initial_state = build_initial_state(
            resume_text=case["resume_text"],
            job_text=case["jd"],
            company_name=case.get("company_name", ""),
            risk_result={"risk_score": 10},
        )

        t0 = time.perf_counter()
        case_failed = False
        state: Dict[str, Any] = {}
        try:
            with patch("agent_pipeline.DDGS", return_value=_MockDDGS()):
                state = graph.invoke(initial_state)
        except Exception as exc:
            case_failed = True
            failures += 1
            state = {"errors": [f"{type(exc).__name__}: {exc}"]}

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(latency_ms)

        reasoning = state.get("reasoning") or {}
        try:
            ReasoningOutput.model_validate(reasoning)
            schema_valid = True
            valid_outputs += 1
        except Exception:
            schema_valid = False

        telemetry = state.get("telemetry") or {}
        node_execs = telemetry.get("node_executions", [])
        pre_critic_entry = next(
            (n for n in node_execs if n.get("node") == "evidence_validator"),
            {},
        )
        pre_critic_unsupported = int(pre_critic_entry.get("unsupported_claims", 0))

        validation = state.get("evidence_validation") or {}
        coverage = float(validation.get("evidence_coverage", 0.0))
        coverages.append(coverage)

        final_unsupported_claims = validation.get("unsupported_claims", [])
        final_unsupported_count = len(final_unsupported_claims)
        total_claims = max(
            1,
            len(reasoning.get("recommendations", []))
            + len(reasoning.get("strengths", []))
            + len(reasoning.get("why_this_matches", []))
            + (1 if reasoning.get("match_summary") else 0),
        )
        final_claim_rate = min(1.0, final_unsupported_count / float(total_claims))
        final_unresolved_claim_rates.append(final_claim_rate)
        if final_unsupported_count > 0:
            final_cases_with_unresolved += 1

        if case.get("expect_unsupported_claims", False):
            unsupported_expected_cases += 1
            if pre_critic_unsupported > 0:
                unsupported_detected_pre_critic += 1

        if pre_critic_unsupported > 0:
            critic_correction_attempts += 1
            if final_unsupported_count == 0:
                critic_corrected_fully += 1

        expect_sufficient = bool(case.get("expect_sufficient_evidence", True))
        routing = state.get("routing_decisions", [])
        critic_executed = any(r == "critic:executed" for r in routing)
        critic_rejected = any(
            r == "critic:rejected_unresolved_or_lower_grounding" for r in routing
        )
        warning_present = bool(state.get("insufficient_evidence_warning"))
        if not expect_sufficient:
            missing_evidence_cases += 1
            if (
                warning_present
                and not critic_executed
                and not validation.get("is_sufficient", True)
            ):
                missing_evidence_handled += 1

        executed_agents = sum(
            1
            for step in state.get("agent_trace", [])
            if not str(step).startswith("⏭️")
        )
        agent_exec_counts.append(executed_agents)

        tokens = telemetry.get("tokens")
        if isinstance(tokens, int):
            reported_tokens_list.append(tokens)

        per_case.append(
            {
                "id": case["id"],
                "category": case["category"],
                "structured_output_valid": schema_valid,
                "is_sufficient_evidence": validation.get("is_sufficient"),
                "expect_sufficient_evidence": expect_sufficient,
                "evidence_coverage": round(coverage, 4),
                "pre_critic_unsupported_claims_count": pre_critic_unsupported,
                "final_unsupported_claims_count": final_unsupported_count,
                "critic_executed": critic_executed,
                "critic_rejected": critic_rejected,
                "insufficient_evidence_warning_present": warning_present,
                "routing_decisions": routing,
                "agent_execution_count": executed_agents,
                "latency_ms": latency_ms,
                "token_usage": tokens if isinstance(tokens, int) else "unavailable",
                "failed": case_failed,
            }
        )

    total = max(len(cases), 1)
    return {
        "evaluation_mode": "deterministic_mocked_pipeline",
        "disclaimer": (
            "LLM and web search responses are deterministic mocks; metrics evaluate "
            "retrieval, deterministic validation, conditional routing, and fallback logic, "
            "not live LLM quality."
        ),
        "cases_evaluated": len(cases),
        "generation_metrics": {
            "unsupported_claim_detection_rate": round(
                (unsupported_detected_pre_critic / float(unsupported_expected_cases))
                if unsupported_expected_cases
                else 1.0,
                4,
            ),
            "unsupported_claim_correction_rate": round(
                (critic_corrected_fully / float(critic_correction_attempts))
                if critic_correction_attempts
                else 1.0,
                4,
            ),
            "final_unresolved_unsupported_claim_rate": round(
                safe_mean(final_unresolved_claim_rates), 4
            ),
            "final_cases_with_unresolved_claims_rate": round(
                final_cases_with_unresolved / float(total), 4
            ),
            "avg_evidence_coverage": round(safe_mean(coverages), 4),
            "structured_output_validity_rate": round(valid_outputs / float(total), 4),
            "missing_evidence_handling_rate": round(
                (missing_evidence_handled / float(missing_evidence_cases))
                if missing_evidence_cases
                else 1.0,
                4,
            ),
        },
        "system_metrics": {
            "avg_execution_latency_ms": round(safe_mean(latencies_ms), 2),
            "avg_agent_execution_count": round(safe_mean(agent_exec_counts), 2),
            "token_usage": (
                sum(reported_tokens_list)
                if reported_tokens_list
                else "unavailable (mocked LLM responses without provider usage metadata)"
            ),
            "failure_rate": round(failures / float(total), 4),
        },
        "per_case": per_case,
    }
