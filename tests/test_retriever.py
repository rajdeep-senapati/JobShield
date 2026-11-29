import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from matching.retriever import (
    RetrieverConfig,
    clear_dense_model_cache,
    get_dense_encoder,
    retrieve_resume_chunks,
    split_resume_into_chunks,
)


SAMPLE_RESUME = """EXPERIENCE
Built JobShield multi-agent career copilot with LangGraph, Hybrid RAG, and Python APIs.

SKILLS
Python, LangGraph, Pydantic, SQL, scikit-learn, rank-bm25.

PROJECTS
Developed ExamSeat scheduling system using React, Flask, and greedy constraint solvers.

ACTIVITIES
Organized college technical fest and coordinated 12 sponsor booths.
"""


class TestHybridRetriever(unittest.TestCase):
    def setUp(self):
        clear_dense_model_cache()
        self._prev_disable = os.environ.pop("JOBSHIELD_DISABLE_DENSE", None)

    def tearDown(self):
        clear_dense_model_cache()
        if self._prev_disable is not None:
            os.environ["JOBSHIELD_DISABLE_DENSE"] = self._prev_disable
        else:
            os.environ.pop("JOBSHIELD_DISABLE_DENSE", None)

    def test_section_aware_chunking_preserves_metadata(self):
        chunks = split_resume_into_chunks(SAMPLE_RESUME)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["chunk_id"], "chunk_001")
        self.assertEqual(chunks[0]["section"], "Experience")
        self.assertIn("LangGraph", chunks[0]["text"])
        self.assertEqual(chunks[1]["section"], "Skills")
        self.assertEqual(chunks[2]["section"], "Projects")

    def test_dense_retrieval_and_rrf_with_custom_encoder(self):
        def fake_dense(chunk_texts, _query):
            # Strongly prefer the Projects chunk via dense signal
            return np.array(
                [0.9 if "ExamSeat" in txt else 0.1 for txt in chunk_texts],
                dtype=float,
            )

        res = retrieve_resume_chunks(
            SAMPLE_RESUME,
            "React Flask web app",
            config=RetrieverConfig(top_k=2, use_dense=True, enable_rerank=True),
            dense_encoder_fn=fake_dense,
        )
        self.assertTrue(res.dense_used)
        self.assertFalse(res.fallback_used)
        self.assertEqual(res.mode, "bm25+dense+rrf+rerank")
        self.assertEqual(len(res.chunks), 2)
        self.assertTrue(any("ExamSeat" in c.text for c in res.chunks))
        self.assertTrue(all(c.chunk_id.startswith("chunk_") for c in res.chunks))

    def test_dense_failure_falls_back_gracefully_to_bm25_tfidf(self):
        def failing_dense(_chunk_texts, _query):
            raise RuntimeError("Simulated embedding model failure")

        res = retrieve_resume_chunks(
            SAMPLE_RESUME,
            "LangGraph Python Hybrid RAG",
            config=RetrieverConfig(top_k=2, use_dense=True, enable_rerank=False),
            dense_encoder_fn=failing_dense,
        )
        self.assertFalse(res.dense_used)
        self.assertTrue(res.fallback_used)
        self.assertIn("RuntimeError", res.fallback_reason)
        self.assertEqual(res.mode, "bm25+tfidf+rrf")
        self.assertEqual(len(res.chunks), 2)
        self.assertIn("LangGraph", res.chunks[0].text)

    def test_lazy_dense_model_cached_across_requests(self):
        import sys
        import types

        mock_model = MagicMock()
        mock_model.encode.return_value = np.array(
            [[1.0, 0.0], [0.2, 0.8], [0.1, 0.9], [0.0, 1.0], [0.95, 0.05]],
            dtype=float,
        )
        ctor = MagicMock(return_value=mock_model)
        fake_st_module = types.SimpleNamespace(SentenceTransformer=ctor)
        with patch.dict(sys.modules, {"sentence_transformers": fake_st_module}):
            m1, err1 = get_dense_encoder("sentence-transformers/all-MiniLM-L6-v2")
            m2, err2 = get_dense_encoder("sentence-transformers/all-MiniLM-L6-v2")
            self.assertIs(m1, m2)
            self.assertEqual(err1, "")
            self.assertEqual(err2, "")
            ctor.assert_called_once()

    def test_rrf_combines_bm25_and_dense_rankings(self):
        # Chunk 0 ranks #1 in BM25, Chunk 1 ranks #1 in dense, Chunk 2 ranks #2 in both -> RRF boosts consistent chunks
        resume = (
            "EXPERIENCE\n"
            "Alpha keyword match beta gamma delta.\n\n"
            "PROJECTS\n"
            "Unrelated words here for testing dense.\n\n"
            "SKILLS\n"
            "Alpha secondary match with balanced signals."
        )

        def fake_dense(texts, _q):
            # Rank chunk 2 highest, chunk 1 second, chunk 0 lowest
            scores = []
            for t in texts:
                if "balanced signals" in t:
                    scores.append(0.95)
                elif "Unrelated" in t:
                    scores.append(0.90)
                else:
                    scores.append(0.20)
            return np.array(scores, dtype=float)

        res = retrieve_resume_chunks(
            resume,
            "Alpha balanced",
            config=RetrieverConfig(top_k=3, use_dense=True, enable_rerank=False),
            dense_encoder_fn=fake_dense,
        )
        self.assertEqual(len(res.chunks), 3)
        self.assertGreater(res.chunks[0].rrf_score, 0.0)


if __name__ == "__main__":
    unittest.main()
