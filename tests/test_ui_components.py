import unittest
from unittest.mock import patch

from ui import components, theme


class TestNeoBrutalistUI(unittest.TestCase):
    def test_theme_css_contains_required_neo_brutalist_tokens(self):
        css = theme.NEO_BRUTALISM_CSS
        self.assertIn("#FFD426", css)
        self.assertIn("#FAF8F3", css)
        self.assertIn("#FF5C8D", css)
        self.assertIn("#22C55E", css)
        self.assertIn("#7C5CFF", css)
        self.assertIn("@media (max-width: 768px)", css)
        self.assertIn(".nb-grid-4", css)
        self.assertTrue(css.startswith("<style>"))
        self.assertTrue(css.endswith("</style>"))
        self.assertNotIn("<meta", css)
        self.assertNotIn("\n\n", css)

    def test_components_escape_html_and_render_clean_markup(self):
        rendered = []

        def fake_markdown(body, unsafe_allow_html=False):
            rendered.append((body, unsafe_allow_html))

        with patch.object(components.st, "markdown", side_effect=fake_markdown):
            components.render_hero()
            components.render_capability_cards()
            components.render_telemetry_cards(
                {
                    "tokens": 1234,
                    "token_usage_status": "reported",
                    "token_savings_pct": 42,
                    "retrieval_mode": "bm25+dense+rrf+rerank",
                    "cost_display": "Free Tier ($0.00)",
                }
            )
            components.render_score_panel(
                label="Match Score",
                score=85,
                caption="Grounded score",
                accent="green",
                badge_text="VERIFIED",
                badge_tone="green",
            )
            components.render_strength_card(
                {
                    "point": "<script>alert(1)</script>Python",
                    "supporting_evidence": "Built <b>APIs</b>",
                    "chunk_id": "chunk_001",
                    "validation_status": "verified",
                    "evidence_confidence": "high",
                }
            )
            components.render_gap_card(
                {"point": "Missing Go", "job_requirement": "Go < 1.22"}
            )
            components.render_recommendation_card(
                {
                    "recommendation": "Highlight Flask & SQL",
                    "chunk_id": "chunk_002",
                    "validation_status": "verified",
                    "evidence_confidence": "high",
                    "related_job_requirement": "REST APIs",
                    "supporting_evidence": "Built Flask APIs",
                }
            )
            components.render_notice_card("Notice", "Body text", accent="pink", badge="warning")
            components.render_empty_state("Nothing here.")

        self.assertEqual(len(rendered), 9)
        self.assertTrue(all(flag for _, flag in rendered))
        strength_html = rendered[4][0]
        self.assertNotIn("<script>", strength_html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", strength_html)


if __name__ == "__main__":
    unittest.main()
