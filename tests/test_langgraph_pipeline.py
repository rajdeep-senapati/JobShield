import os
import unittest
from unittest.mock import patch

from agent_pipeline import (
    build_initial_state,
    build_jobshield_graph,
    route_after_evidence_validation,
    route_company_verification,
)
from matching.retriever import RetrieverConfig
from matching.schemas import ReasoningOutput


class _FakeStructured:
    def __init__(self, handler):
        self._handler = handler

    def invoke(self, prompt):
        return self._handler(prompt)


class _FakeLLM:
    def __init__(self, model_name, structured_handler=None, invoke_handler=None):
        self.model = model_name
        self._structured_handler = structured_handler
        self._invoke_handler = invoke_handler

    def with_structured_output(self, _schema, **_kwargs):
        return _FakeStructured(self._structured_handler)

    def invoke(self, prompt):
        if self._invoke_handler is None:
            raise RuntimeError("No invoke handler configured")
        return self._invoke_handler(prompt)


class _FakeResponse:
    def __init__(self, content, total_tokens=None):
        self.content = content
        self.usage_metadata = (
            {"total_tokens": total_tokens, "input_tokens": 50, "output_tokens": 50}
            if total_tokens is not None
            else None
        )
        self.response_metadata = {}


class TestLangGraphPipeline(unittest.TestCase):
    def setUp(self):
        self._prev = os.environ.get("JOBSHIELD_DISABLE_DENSE")
        os.environ["JOBSHIELD_DISABLE_DENSE"] = "1"

    def tearDown(self):
        if self._prev is None:
            os.environ.pop("JOBSHIELD_DISABLE_DENSE", None)
        else:
            os.environ["JOBSHIELD_DISABLE_DENSE"] = self._prev

    def test_missing_api_key_raises_value_error(self):
        with self.assertRaises(ValueError):
            build_jobshield_graph("")

    def test_conditional_routing_functions(self):
        self.assertEqual(
            route_company_verification({"company_name": ""}),
            "hybrid_rag_matcher",
        )
        self.assertEqual(
            route_company_verification({"company_name": "   "}),
            "hybrid_rag_matcher",
        )
        self.assertEqual(
            route_company_verification({"company_name": "Stripe"}),
            "web_verifier",
        )
        self.assertEqual(
            route_after_evidence_validation(
                {"evidence_validation": {"is_sufficient": False, "requires_critic_review": True}}
            ),
            "finalize_report",
        )
        self.assertEqual(
            route_after_evidence_validation(
                {"evidence_validation": {"is_sufficient": True, "requires_critic_review": True}}
            ),
            "critic_refiner",
        )
        self.assertEqual(
            route_after_evidence_validation(
                {"evidence_validation": {"is_sufficient": True, "requires_critic_review": False}}
            ),
            "finalize_report",
        )

    def test_company_verification_skipped_when_no_company_supplied(self):
        matcher_out = ReasoningOutput(
            match_score=82,
            match_summary="Strong Python and LangGraph match.",
            strengths=[
                {
                    "point": "LangGraph experience",
                    "evidence": "Built multi-agent LangGraph workflows in Python.",
                    "chunk_id": "chunk_001",
                }
            ],
            recommendations=[
                {
                    "recommendation": "Highlight multi-agent LangGraph workflows in Python.",
                    "supporting_evidence": "Built multi-agent LangGraph workflows in Python.",
                    "chunk_id": "chunk_001",
                    "related_job_requirement": "LangGraph workflows",
                }
            ],
        )
        smart_llm = _FakeLLM("mock-smart", structured_handler=lambda _p: matcher_out)
        fast_llm = _FakeLLM("mock-fast")

        graph = build_jobshield_graph(
            "mock-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            retriever_config=RetrieverConfig(top_k=3, use_dense=False),
        )
        with patch("agent_pipeline.DDGS") as mock_ddgs:
            state = graph.invoke(
                build_initial_state(
                    resume_text="EXPERIENCE\nBuilt multi-agent LangGraph workflows in Python.",
                    job_text="Hiring LangGraph Python Engineer.",
                    company_name="",
                )
            )
            mock_ddgs.assert_not_called()

        self.assertIn("company_verification:skipped", state["routing_decisions"])
        self.assertEqual(state["web_verification_details"]["verification_status"], "skipped")
        self.assertEqual(state["reasoning"]["match_score"], 82)

    def test_critic_skipped_when_evidence_is_insufficient(self):
        critic_called = {"count": 0}

        def bad_critic(_p):
            critic_called["count"] += 1
            return _FakeResponse("Should never run")

        matcher_out = ReasoningOutput(
            match_score=20,
            match_summary="Culinary background only.",
            recommendations=[
                {
                    "recommendation": "Mention embedded firmware experience.",
                    "supporting_evidence": "",
                }
            ],
        )
        smart_llm = _FakeLLM("mock-smart", structured_handler=lambda _p: matcher_out)
        fast_llm = _FakeLLM("mock-fast", structured_handler=bad_critic, invoke_handler=bad_critic)

        graph = build_jobshield_graph(
            "mock-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            retriever_config=RetrieverConfig(top_k=3, use_dense=False),
        )
        state = graph.invoke(
            build_initial_state(
                resume_text="EXPERIENCE\nBaked sourdough bread and managed bakery counter.",
                job_text="Senior Embedded Firmware C++ RTOS Engineer.",
                company_name="",
            )
        )
        self.assertEqual(critic_called["count"], 0)
        self.assertFalse(state["evidence_validation"]["is_sufficient"])
        self.assertTrue(bool(state["insufficient_evidence_warning"]))
        self.assertIn(
            "evidence_validation:insufficient_evidence->skip_critic",
            state["routing_decisions"],
        )

    def test_critic_failure_preserves_original_validated_matcher_output(self):
        matcher_out = ReasoningOutput(
            match_score=74,
            match_summary="Matches Flask and PostgreSQL.",
            strengths=[
                {
                    "point": "Flask APIs",
                    "evidence": "Built Flask REST APIs with PostgreSQL.",
                    "chunk_id": "chunk_001",
                }
            ],
            recommendations=[
                {
                    "recommendation": "Highlight Flask REST APIs handling 999999 requests.",
                    "supporting_evidence": "Built Flask REST APIs handling 999999 requests.",
                    "chunk_id": "chunk_001",
                    "related_job_requirement": "REST APIs",
                }
            ],
        )

        def fail_critic(_p):
            raise RuntimeError("Groq rate limit in critic")

        smart_llm = _FakeLLM("mock-smart", structured_handler=lambda _p: matcher_out)
        fast_llm = _FakeLLM("mock-fast", structured_handler=fail_critic, invoke_handler=fail_critic)

        graph = build_jobshield_graph(
            "mock-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            retriever_config=RetrieverConfig(top_k=3, use_dense=False),
        )
        state = graph.invoke(
            build_initial_state(
                resume_text="EXPERIENCE\nBuilt Flask REST APIs with PostgreSQL for university student course registration and automated grading.",
                job_text="Backend Engineer with Flask and PostgreSQL.",
                company_name="",
            )
        )
        self.assertIn("critic:failed_preserved_matcher", state["routing_decisions"])
        self.assertEqual(state["reasoning"]["match_score"], 74)
        self.assertTrue(
            any("critic_refiner" in err for err in state["errors"])
        )

    def test_critic_markdown_table_output_falls_back_cleanly(self):
        matcher_out = ReasoningOutput(
            match_score=74,
            match_summary="Matches Flask and PostgreSQL.",
            recommendations=[
                {
                    "recommendation": "Highlight Flask REST APIs handling 999999 requests.",
                    "supporting_evidence": "Built Flask REST APIs handling 999999 requests.",
                    "chunk_id": "chunk_001",
                    "related_job_requirement": "REST APIs",
                }
            ],
        )

        def fail_structured(_p):
            raise RuntimeError("tool call failed")

        def markdown_table_invoke(_p):
            return _FakeResponse(
                "**Grounded Recommendations**\n"
                "| # | Recommendation | Chunk ID |\n"
                "|---|---|---|\n"
                "| 1 | Add API details | chunk_001 |\n"
            )

        smart_llm = _FakeLLM("mock-smart", structured_handler=lambda _p: matcher_out)
        fast_llm = _FakeLLM(
            "mock-fast",
            structured_handler=fail_structured,
            invoke_handler=markdown_table_invoke,
        )
        graph = build_jobshield_graph(
            "mock-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            retriever_config=RetrieverConfig(top_k=3, use_dense=False),
        )
        state = graph.invoke(
            build_initial_state(
                resume_text="EXPERIENCE\nBuilt Flask REST APIs with PostgreSQL for university student course registration and automated grading.",
                job_text="Backend Engineer with Flask and PostgreSQL.",
                company_name="",
            )
        )
        self.assertIn("critic:failed_preserved_matcher", state["routing_decisions"])
        self.assertFalse(
            any(r.startswith("|") for r in state["reasoning"]["resume_improvements"])
        )

    def test_invalid_model_output_retries_and_falls_back_gracefully(self):
        def broken_model(_prompt):
            raise ValueError("Malformed JSON output")

        smart_llm = _FakeLLM("mock-smart", structured_handler=broken_model, invoke_handler=broken_model)
        fast_llm = _FakeLLM("mock-fast", structured_handler=broken_model, invoke_handler=broken_model)

        graph = build_jobshield_graph(
            "mock-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            max_retries=2,
            retriever_config=RetrieverConfig(top_k=3, use_dense=False),
        )
        state = graph.invoke(
            build_initial_state(
                resume_text="EXPERIENCE\nBuilt Python data pipelines and SQL dashboards.",
                job_text="Data Engineer with Python and SQL.",
                company_name="",
                max_retries=2,
            )
        )
        self.assertEqual(state["retry_count"], 2)
        self.assertGreaterEqual(len(state["errors"]), 2)
        self.assertEqual(state["reasoning"]["match_score"], 0)
        self.assertIn("failed to return valid structured output", state["reasoning"]["match_summary"])
        self.assertEqual(state["telemetry"]["failure_count"], len(state["errors"]))

    def test_full_happy_path_with_company_verification_and_token_tracking(self):
        matcher_out = ReasoningOutput(
            match_score=90,
            match_summary="Excellent fit for Gen AI Engineer.",
            strengths=[
                {
                    "point": "LangGraph and RAG",
                    "evidence": "Built JobShield with LangGraph, Hybrid RAG, and Python.",
                    "chunk_id": "chunk_001",
                }
            ],
            recommendations=[
                {
                    "recommendation": "Lead with your JobShield LangGraph and Hybrid RAG project.",
                    "supporting_evidence": "Built JobShield with LangGraph, Hybrid RAG, and Python.",
                    "chunk_id": "chunk_001",
                    "related_job_requirement": "LangGraph and RAG",
                }
            ],
        )

        smart_llm = _FakeLLM("mock-smart", structured_handler=lambda _p: matcher_out)
        fast_llm = _FakeLLM(
            "mock-fast",
            invoke_handler=lambda _p: _FakeResponse(
                "Public search snippets reference Acme AI careers; not independent verification.",
                total_tokens=140,
            ),
        )

        class _FakeDDGS:
            def text(self, _q, max_results=3):
                return [
                    {
                        "title": "Acme AI Careers",
                        "href": "https://acme.example/jobs",
                        "body": "Open engineering roles at Acme AI.",
                    }
                ]

        graph = build_jobshield_graph(
            "mock-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            retriever_config=RetrieverConfig(top_k=3, use_dense=False),
        )
        with patch("agent_pipeline.DDGS", return_value=_FakeDDGS()):
            state = graph.invoke(
                build_initial_state(
                    resume_text="EXPERIENCE\nBuilt JobShield with LangGraph, Hybrid RAG, and Python.",
                    job_text="Gen AI Engineer skilled in LangGraph, Hybrid RAG, and Python.",
                    company_name="Acme AI",
                )
            )
        self.assertIn("company_verification:executed", state["routing_decisions"])
        self.assertEqual(
            state["web_verification_details"]["verification_status"],
            "sources_found",
        )
        self.assertEqual(
            state["web_verification_details"]["sources"][0]["source_url"],
            "https://acme.example/jobs",
        )
        self.assertEqual(state["telemetry"]["tokens"], 140)
        self.assertEqual(state["telemetry"]["billing_tier"], "Groq Free Tier")

    def test_web_search_failure_and_empty_results_do_not_claim_verification(self):
        matcher_out = ReasoningOutput(
            match_score=80,
            match_summary="Strong Python match.",
            strengths=[
                {
                    "point": "Python APIs",
                    "evidence": "Built JobShield with LangGraph, Hybrid RAG, and Python.",
                    "chunk_id": "chunk_001",
                }
            ],
        )
        smart_llm = _FakeLLM("mock-smart", structured_handler=lambda _p: matcher_out)
        fast_llm = _FakeLLM("mock-fast")

        class _FailingDDGS:
            def text(self, _q, max_results=3):
                raise ConnectionError("network blocked")

        graph = build_jobshield_graph(
            "mock-key",
            fast_llm=fast_llm,
            smart_llm=smart_llm,
            retriever_config=RetrieverConfig(top_k=3, use_dense=False),
        )
        with patch("agent_pipeline.DDGS", return_value=_FailingDDGS()):
            state = graph.invoke(
                build_initial_state(
                    resume_text="EXPERIENCE\nBuilt JobShield with LangGraph, Hybrid RAG, and Python.",
                    job_text="Gen AI Engineer skilled in LangGraph, Hybrid RAG, and Python.",
                    company_name="Unknown Corp",
                )
            )
        self.assertEqual(state["web_verification_details"]["verification_status"], "error")
        self.assertIn("Could not verify", state["web_verification"])
        self.assertEqual(state["reasoning"]["match_score"], 80)


if __name__ == "__main__":
    unittest.main()
