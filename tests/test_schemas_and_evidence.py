import unittest

from pydantic import ValidationError

from matching.evidence import validate_evidence
from matching.schemas import (
    GapItem,
    ReasoningOutput,
    RecommendationItem,
    StrengthItem,
    WebSource,
    WebVerificationResult,
)


class TestSchemasAndEvidence(unittest.TestCase):
    def test_reasoning_output_backward_compatible_sync(self):
        # Legacy string-only resume_improvements populates structured recommendations
        out_legacy = ReasoningOutput(
            match_score=75,
            match_summary="Solid fit.",
            strengths=[StrengthItem(point="Python", evidence="Built Python APIs")],
            gaps=[GapItem(point="Missing Go", job_requirement="Go backend")],
            resume_improvements=["Highlight Python API design."],
        )
        self.assertEqual(len(out_legacy.recommendations), 1)
        self.assertEqual(
            out_legacy.recommendations[0].recommendation,
            "Highlight Python API design.",
        )
        self.assertEqual(out_legacy.strengths[0].supporting_evidence, "Built Python APIs")
        self.assertEqual(out_legacy.gaps[0].related_job_requirement, "Go backend")

        # Structured recommendations populate legacy resume_improvements list
        out_new = ReasoningOutput(
            match_score=80,
            match_summary="Strong fit.",
            recommendations=[
                RecommendationItem(
                    recommendation="Emphasize LangGraph pipeline orchestration.",
                    supporting_evidence="Built LangGraph workflow",
                    chunk_id="chunk_001",
                    evidence_confidence="high",
                    validation_status="verified",
                    related_job_requirement="LangGraph orchestration",
                )
            ],
        )
        self.assertEqual(
            out_new.resume_improvements,
            ["Emphasize LangGraph pipeline orchestration."],
        )

    def test_invalid_match_score_rejected(self):
        with self.assertRaises(ValidationError):
            ReasoningOutput(match_score=120, match_summary="Invalid score")

    def test_web_verification_schema_retains_sources(self):
        res = WebVerificationResult(
            company_name="Acme",
            verification_status="sources_found",
            summary="Snippets found.",
            sources=[
                WebSource(
                    source_title="Acme Careers",
                    source_url="https://acme.example/careers",
                    evidence_snippet="Official careers page.",
                    verification_status="retrieved",
                )
            ],
        )
        self.assertEqual(res.sources[0].source_title, "Acme Careers")
        self.assertEqual(res.sources[0].source_url, "https://acme.example/careers")

    def test_evidence_validator_detects_insufficient_chunks(self):
        reasoning = {
            "match_score": 40,
            "match_summary": "Guessing fit.",
            "recommendations": [
                {
                    "recommendation": "Add Kubernetes cluster metrics.",
                    "supporting_evidence": "",
                }
            ],
        }
        updated, validation = validate_evidence(
            reasoning=reasoning,
            retrieved_chunks=[],
            job_text="Senior Kubernetes Engineer",
        )
        self.assertFalse(validation.is_sufficient)
        self.assertFalse(validation.requires_critic_review)
        self.assertEqual(validation.validation_status, "insufficient_evidence")
        self.assertTrue(bool(validation.insufficient_evidence_warning))
        self.assertEqual(updated["evidence_status"], "insufficient_evidence")

    def test_evidence_validator_flags_unsupported_numeric_claims(self):
        chunks = [
            "Built Flask REST APIs backed by PostgreSQL for university course registration."
        ]
        reasoning = {
            "match_score": 78,
            "match_summary": "Good Python match.",
            "strengths": [
                {
                    "point": "Flask API engineering",
                    "evidence": "Built Flask REST APIs backed by PostgreSQL for university course registration.",
                    "chunk_id": "chunk_001",
                }
            ],
            "recommendations": [
                {
                    "recommendation": "Highlight that your Flask APIs served 250000 users with 45% latency reduction.",
                    "supporting_evidence": "Served 250000 users with 45% latency reduction.",
                    "chunk_id": "chunk_001",
                    "related_job_requirement": "Scalable REST APIs",
                }
            ],
        }
        _, validation = validate_evidence(
            reasoning=reasoning,
            retrieved_chunks=chunks,
            job_text="Python Backend Engineer building Flask REST APIs and PostgreSQL.",
        )
        self.assertTrue(validation.is_sufficient)
        self.assertTrue(validation.requires_critic_review)
        self.assertTrue(any("250000" in c or "45%" in c for c in validation.unsupported_claims))

    def test_evidence_validator_passes_grounded_claims_without_critic(self):
        chunks = [
            "Built JobShield multi-agent copilot using LangGraph, Hybrid RAG, and Python."
        ]
        reasoning = {
            "match_score": 85,
            "match_summary": "Strong match on LangGraph and RAG.",
            "strengths": [
                {
                    "point": "LangGraph and Hybrid RAG experience",
                    "evidence": "Built JobShield multi-agent copilot using LangGraph, Hybrid RAG, and Python.",
                    "chunk_id": "chunk_001",
                }
            ],
            "recommendations": [
                {
                    "recommendation": "Feature JobShield LangGraph and Hybrid RAG architecture prominently.",
                    "supporting_evidence": "Built JobShield multi-agent copilot using LangGraph, Hybrid RAG, and Python.",
                    "chunk_id": "chunk_001",
                    "related_job_requirement": "LangGraph and RAG systems",
                }
            ],
        }
        _, validation = validate_evidence(
            reasoning=reasoning,
            retrieved_chunks=chunks,
            job_text="Gen AI Engineer with LangGraph and Hybrid RAG in Python.",
        )
        self.assertTrue(validation.is_sufficient)
        self.assertFalse(validation.requires_critic_review)
        self.assertEqual(validation.evidence_coverage, 1.0)
        self.assertEqual(validation.validation_status, "passed")

    def test_evidence_validator_flags_unsupported_numbers_in_summary_and_why(self):
        chunks = [
            "Built JobShield multi-agent copilot using LangGraph, Hybrid RAG, and Python."
        ]
        reasoning = {
            "match_score": 85,
            "match_summary": "Candidate led 12 teams across 4 countries.",
            "why_this_matches": ["Delivered 99% uptime on production APIs."],
            "recommendations": [],
        }
        _, validation = validate_evidence(
            reasoning=reasoning,
            retrieved_chunks=chunks,
            job_text="Gen AI Engineer with LangGraph and Hybrid RAG in Python.",
        )
        self.assertTrue(any("12" in c or "4" in c for c in validation.unsupported_claims))
        self.assertTrue(any("99%" in c for c in validation.unsupported_claims))


if __name__ == "__main__":
    unittest.main()
