import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock

from docx import Document

from analysis.analyzer import _filter_reasoning
from evaluation.evaluate_grounding import evaluate_grounding_and_system
from evaluation.evaluate_retrieval import evaluate_retrieval
from matching.observability import (
    extract_provider_token_usage,
    finalize_pipeline_telemetry,
    record_node_execution,
    redact_sensitive_text,
)
from resume.cleaner import clean_resume_text
from resume.parser import extract_resume_text
from risk.analyzer import assess_risk


class TestObservabilityAndExistingModules(unittest.TestCase):
    def test_redact_sensitive_text_masks_keys_and_pii(self):
        raw = (
            "Error using gsk_secret1234567890abcdef and Bearer tok_abcdefghij "
            "for user john.doe@example.com phone +1-555-234-5678"
        )
        redacted = redact_sensitive_text(raw)
        self.assertNotIn("gsk_secret", redacted)
        self.assertNotIn("tok_abcdefghij", redacted)
        self.assertNotIn("john.doe@example.com", redacted)
        self.assertNotIn("555-234-5678", redacted)
        self.assertIn("[REDACTED_KEY]", redacted)
        self.assertIn("[REDACTED_EMAIL]", redacted)

    def test_token_usage_not_invented_when_unavailable(self):
        no_meta = MagicMock()
        no_meta.usage_metadata = None
        no_meta.response_metadata = {}
        usage = extract_provider_token_usage(no_meta)
        self.assertFalse(usage["available"])
        self.assertIsNone(usage["total_tokens"])

        telemetry = record_node_execution(
            {},
            node="hybrid_rag_matcher",
            status="executed",
            duration_ms=12.5,
            model="mock-model",
            token_usage=usage,
        )
        final = finalize_pipeline_telemetry(
            telemetry,
            request_id="req123",
            routing_decisions=["company_verification:skipped"],
            retry_count=0,
            errors=[],
        )
        self.assertEqual(final["token_usage_status"], "unavailable")
        self.assertIsNone(final["tokens"])
        self.assertEqual(final["billing_tier"], "Groq Free Tier")
        self.assertEqual(final["est_cost_usd"], 0.0)

    def test_provider_token_usage_extracted_when_present(self):
        resp = MagicMock()
        resp.usage_metadata = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        usage = extract_provider_token_usage(resp)
        self.assertTrue(usage["available"])
        self.assertEqual(usage["total_tokens"], 150)

    def test_existing_cleaner_and_safety_filter(self):
        cleaned = clean_resume_text("F ull-Stack   Developer\n\n\n\nT echnical Skills")
        self.assertIn("Full-Stack Developer", cleaned)
        self.assertIn("Technical Skills", cleaned)

        filtered = _filter_reasoning(
            {
                "why_this_matches": ["Python match", "Pay registration fee upfront"],
                "resume_improvements": ["Highlight SQL", "Send Aadhaar and OTP"],
                "things_to_consider": ["Clarify timeline", "Provide bank details"],
            }
        )
        self.assertEqual(filtered["why_this_matches"], ["Python match"])
        self.assertEqual(filtered["resume_improvements"], ["Highlight SQL"])
        self.assertEqual(filtered["things_to_consider"], ["Clarify timeline"])

    def test_assess_risk_with_mocked_client(self):
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = json.dumps(
            {
                "risk_score": 85,
                "signals": ["registration fee", "otp request"],
                "explanations": ["Requests upfront fee and OTP."],
            }
        )
        mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
        res = assess_risk("Pay registration fee and share OTP.", mock_client)
        self.assertEqual(res["risk_level"], "high")
        self.assertTrue(res["requires_confirmation"])

    def test_evaluation_framework_runs_deterministically(self):
        ret = evaluate_retrieval(top_k=2, include_dense=False)
        self.assertIn("hybrid_bm25_tfidf_rrf", ret)
        grounding = evaluate_grounding_and_system(use_dense=False)
        self.assertEqual(grounding["generation_metrics"]["structured_output_validity_rate"], 1.0)
        self.assertEqual(grounding["generation_metrics"]["missing_evidence_handling_rate"], 1.0)
        self.assertIn("unsupported_claim_detection_rate", grounding["generation_metrics"])
        self.assertIn("unsupported_claim_correction_rate", grounding["generation_metrics"])
        self.assertIn("final_unresolved_unsupported_claim_rate", grounding["generation_metrics"])

    def test_resume_parser_extracts_docx_and_validates_inputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "sample_resume.docx")
            doc = Document()
            doc.add_paragraph("EXPERIENCE")
            doc.add_paragraph("Built Python REST APIs and SQL pipelines.")
            doc.save(docx_path)

            extracted = extract_resume_text(docx_path)
            self.assertIn("Built Python REST APIs", extracted)

            bad_path = os.path.join(tmpdir, "resume.txt")
            with open(bad_path, "w", encoding="utf-8") as fh:
                fh.write("hello")
            with self.assertRaises(ValueError):
                extract_resume_text(bad_path)

            with self.assertRaises(FileNotFoundError):
                extract_resume_text(os.path.join(tmpdir, "missing.pdf"))


if __name__ == "__main__":
    unittest.main()
