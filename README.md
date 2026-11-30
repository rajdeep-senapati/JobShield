# 🛡️ JobShield 3.0

### Evidence-Grounded, Conditionally Routed Agentic Career Intelligence System

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/Inference-Groq-F55036)](https://groq.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pydantic](https://img.shields.io/badge/Validation-Pydantic-E92063)](https://docs.pydantic.dev/)

> **Risk Gate → Conditional Company Web Check → Section-Aware Hybrid RAG → Grounded ATS Matcher → Deterministic Evidence Validator → Conditional Critic → Final Report**

JobShield 3.0 is an upgrade to the JobShield career verification and resume-matching application. It combines heuristic job-scam risk analysis, conditional company web lookup, section-aware Hybrid RAG over resume chunks, Pydantic structured output with chunk-level citations, deterministic evidence validation, conditional critic refinement, and PII-safe observability on Groq's free tier.

---

## 🏗️ JobShield 3.0 Architecture

After resume parsing (`resume/parser.py`, `resume/cleaner.py`) and the optional high-risk confirmation gate (`risk/analyzer.py`, `analysis/analyzer.py`), `app.py` invokes the compiled LangGraph workflow in `agent_pipeline.py`.

```mermaid
flowchart TD
    UI[Streamlit UI: Resume + JD + Optional Company] --> RiskGate{Risk Analysis Enabled & Score >= 70?}
    RiskGate -->|Yes, unconfirmed| Confirm[User Reviews & Confirms Safety Gate]
    Confirm --> GraphStart
    RiskGate -->|No or Confirmed| GraphStart((START))

    GraphStart --> RouteCompany{Company Name Provided?}
    RouteCompany -->|Yes| WebVerifier[web_verifier: DuckDuckGo + Fast LLM Summary]
    RouteCompany -->|No| Matcher
    WebVerifier --> Matcher[hybrid_rag_matcher: Hybrid RAG + Structured ReasoningOutput]

    Matcher --> Validator[evidence_validator: Deterministic Chunk & Claim Grounding Check]
    Validator --> RouteCritic{Sufficient Evidence & Review Needed?}

    RouteCritic -->|Insufficient Evidence| Finalize[finalize_report: Normalize State & Telemetry]
    RouteCritic -->|Sufficient & Grounded| Finalize
    RouteCritic -->|Sufficient & Needs Review| Critic[critic_refiner: Grounded Recommendation Refinement]
    Critic -->|Success or Fallback on Failure| Finalize

    Finalize --> GraphEnd((END))
    GraphEnd --> Render[Results, Source Citations, Trace & Free-Tier Telemetry]
```

### Node & Agent Responsibilities

| Node | Type | Responsibility |
|---|---|---|
| `web_verifier` | Conditional LLM + Search | Runs DuckDuckGo search (`ddgs`) when `company_name` is supplied; retains `source_title`, `source_url`, `evidence_snippet`, and `verification_status`. Never presents LLM synthesis as independent employer verification. |
| `hybrid_rag_matcher` | Retrieval + Structured LLM | Runs section-aware Hybrid RAG (`matching/retriever.py`), generates `ReasoningOutput` with retry/fallback handling, strips safety terms, and short-circuits safely if zero chunks are retrieved. |
| `evidence_validator` | Deterministic Guardrail | Checks chunk sufficiency, JD relevance overlap, valid `chunk_id` citations, textual evidence overlap, and unsupported numeric claims (`matching/evidence.py`). |
| `critic_refiner` | Conditional LLM Critic | Executes only when evidence is sufficient and recommendations need grounding review. Rewrites up to 4 grounded recommendations; on error or lower grounding score, preserves the validated matcher output. |
| `finalize_report` | Deterministic Normalizer | Ensures consistent final state fields, attaches `insufficient_evidence_warning` when triggered, and finalizes PII-safe telemetry (`matching/observability.py`). |

### Conditional Routing Rules

- **Input Routing (`route_company_verification`):** Executes `web_verifier` only when a non-empty `company_name` is provided; otherwise skips external web search and sets `verification_status="skipped"`.
- **Post-Validation Routing (`route_after_evidence_validation`):**
  - `is_sufficient == False` (or matcher failed) → routes directly to `finalize_report` (skips `critic_refiner` so suggestions are never manufactured) and attaches an explicit `insufficient_evidence_warning`.
  - `is_sufficient == True` and `requires_critic_review == True` → routes to `critic_refiner`.
  - `is_sufficient == True` and `requires_critic_review == False` → routes directly to `finalize_report`.

---

## 🔎 Hybrid Retrieval Architecture (`matching/retriever.py`)

1. **Section-Aware Chunking (`split_resume_into_chunks`):** Splits resumes by section headers (`Experience`, `Skills`, `Projects`, `Education`, etc.) and paragraph/line limits while preserving `chunk_id` (`chunk_001`, ...), `section`, and original `text`.
2. **Sparse Lexical Retrieval:** Computes `BM25Okapi` scores over tokenized resume chunks.
3. **Dense Neural Retrieval (with Lexical Fallback):** Lazily loads and process-caches `sentence-transformers/all-MiniLM-L6-v2` once via `get_dense_encoder()` so models are never downloaded per request. If `sentence-transformers` is unavailable, disabled (`JOBSHIELD_DISABLE_DENSE=1`), or fails to load/encode, retrieval gracefully falls back to TF-IDF cosine similarity (`bm25+tfidf+rrf`), never mislabeling TF-IDF as neural embeddings.
4. **Reciprocal Rank Fusion (RRF):** Combines BM25 and dense (or TF-IDF fallback) rankings using configurable `rrf_k=60`.
5. **Optional Lightweight Reranking:** Deterministic bigram + keyword-coverage + section signal reranking (`rerank_mode="lightweight"`), requiring zero extra model downloads.

---

## 🛡️ Evidence-Grounding Mechanism (`matching/schemas.py`, `matching/evidence.py`)

- **Structured Citations:** `StrengthItem` and `RecommendationItem` record `supporting_evidence`, `chunk_id`, `evidence_confidence`, `validation_status`, and `related_job_requirement`, while preserving backward-compatible `resume_improvements: List[str]` and `evidence: str` fields on `ReasoningOutput`.
- **Company Research Provenance:** `WebVerificationResult` stores `company_name`, `verification_status`, `summary`, a `disclaimer`, and `sources` (`source_title`, `source_url`, `evidence_snippet`, `verification_status`).
- **Deterministic Checks:** `validate_evidence()` verifies retrieved chunk sufficiency, unknown `chunk_id` citations, evidence overlap against retrieved chunks, safety-term leakage, and numeric claims absent from retrieved chunks.

---

## 📊 Observability & Free-Tier Telemetry (`matching/observability.py`)

- Tracks `request_id`, per-node execution (`node_executions` with `status`, `duration_ms`, `model`), `retrieval_duration_ms`, `retrieved_chunk_count`, `retrieval_mode`, `routing_decisions`, `retry_count`, and `failure_details`.
- **Honest Token & Billing Reporting:** Extracts `usage_metadata` / `token_usage` only when returned by the provider; marks unavailable counts as `token_usage_status="unavailable"` instead of inventing estimates, and reports Groq usage accurately as `Groq Free Tier` (`Free Tier ($0.00)`).
- **PII-Safe Redaction:** `redact_sensitive_text()` masks Groq API keys, bearer tokens, emails, and phone numbers, and avoids logging complete resumes.

---

## 🧪 Evaluation Methodology & Measured Benchmark (`evaluation/`)

The evaluation suite ([evaluation/dataset/benchmark.json](file:///d:/Projects/JobShield/evaluation/dataset/benchmark.json)) contains **9 documented scenarios** covering strong skill matches, missing mandatory skills, partial matches, irrelevant resume content, missing experience, unsupported numerical claims in recommendations, unsupported numerical claims in `match_summary` and `why_this_matches`, critic rejection when claims remain unresolved, and insufficient retrieval evidence.

Run the deterministic evaluation suite locally (no paid API or LLM-as-a-judge required):

```bash
# Lexical fallback benchmark only:
python -m evaluation.run_evaluation

# Both lexical fallback and SentenceTransformer dense retrieval:
python -m evaluation.run_evaluation --include-dense
```

This writes a machine-readable JSON report to [evaluation/reports/latest_eval.json](file:///d:/Projects/JobShield/evaluation/reports/latest_eval.json).

### Actual Measured Results (`evaluation/reports/latest_eval.json`, `top_k=2`, `dense_retrieval_enabled=true`)

**Retrieval Benchmark (7 cases with ground-truth relevant chunks):**

| Strategy | Precision@2 | Recall@2 | MRR | Avg Latency (ms) |
|---|---:|---:|---:|---:|
| `bm25_only` | 0.6429 | 0.9286 | 0.9286 | 0.269 |
| `tfidf_cosine_only` | 0.6429 | 0.9286 | 0.8571 | 6.800 |
| `hybrid_bm25_tfidf_rrf` (fallback + lightweight rerank) | 0.7143 | 1.0000 | 1.0000 | 3.275 |
| `hybrid_bm25_dense_rrf` (`all-MiniLM-L6-v2` + lightweight rerank) | 0.7143 | 1.0000 | 1.0000 | 2264.181 |

**Deterministic Grounding & System Benchmark (9 cases; mocked LLM & web responses):**

- `unsupported_claim_detection_rate`: `1.0` (3/3 unsupported-claim cases flagged pre-critic by `evidence_validator`)
- `unsupported_claim_correction_rate`: `0.6667` (2/3 resolved cleanly by the critic; the 3rd intentionally simulates an unresolved critic output that is rejected and falls back to the matcher with validation warnings retained)
- `final_unresolved_unsupported_claim_rate`: `0.0556` (`final_cases_with_unresolved_claims_rate`: `0.1111`, i.e., 1/9 cases)
- `avg_evidence_coverage`: `0.6667`
- `structured_output_validity_rate`: `1.0`
- `missing_evidence_handling_rate`: `1.0` (both `irrelevant_resume_content` and `insufficient_retrieval_evidence` emitted `insufficient_evidence_warning` and skipped `critic_refiner`)
- `avg_execution_latency_ms`: `47.86` ms (with dense retrieval warmed)
- `avg_agent_execution_count`: `2.56`
- `token_usage`: `unavailable (mocked LLM responses without provider usage metadata)`
- `failure_rate`: `0.0`

**Benchmark Scope & Limitations:**
- **Mocked LLM & Web Responses:** The grounding/system evaluation uses deterministic mocked LLM and DuckDuckGo responses to test retrieval, validation, conditional routing, critic rejection, and fallback handling; it does **not** measure live Groq model quality.
- **Small Synthetic Corpus:** The 9-case benchmark is a compact regression set designed around key failure modes rather than a large real-world hiring dataset.
- **Hardware/Runtime Latency:** Measured latencies depend on local CPU and model cache state—`hybrid_bm25_dense_rrf` averaged `2264.181 ms` due to `15667.93 ms` cold-start model load on the first query (`20.683–38.531 ms` once warmed).

---

## ✅ Running Tests

All unit, regression, and integration tests mock external Groq and DuckDuckGo dependencies and run offline:

```bash
python -m unittest discover -s tests -v
```

Test modules in `tests/`:
- `tests/test_retriever.py` — section chunking, dense retrieval, RRF, lazy model caching, and lexical fallback on embedding failure.
- `tests/test_schemas_and_evidence.py` — Pydantic schema validation/backward compatibility, insufficient evidence detection, and unsupported numeric claim checks across recommendations, `match_summary`, and `why_this_matches`.
- `tests/test_observability_and_existing.py` — PII/key redaction, honest token tracking, free-tier telemetry, resume parsing (`DOCX`/validation), resume cleaner, safety filter, mocked risk analysis, and evaluation runner.
- `tests/test_langgraph_pipeline.py` — deterministic routing, company verification skipping, insufficient-evidence critic skipping, critic failure fallback, 7 regression scenarios for critic grounding/rejection/no-evidence handling, retry/fallback on invalid model output, missing API key error, and full-graph integration.

---

## 🚀 Installation, Environment Variables & Deployment

### Local Setup

```bash
git clone https://github.com/rajdeep-senapati/JobShield.git
cd JobShield
python -m venv .jobshield-env
# Windows PowerShell: .\.jobshield-env\Scripts\Activate.ps1
# macOS/Linux: source .jobshield-env/bin/activate
pip install -r requirements.txt
```

### Environment Variables

Create `.env` in the repository root (never commit secrets):

```env
GROQ_API_KEY=your_groq_api_key
# Optional: set to 1 to force lexical BM25 + TF-IDF retrieval without loading sentence-transformers
# JOBSHIELD_DISABLE_DENSE=1
```

### Run Locally

```bash
streamlit run app.py
```

### Streamlit Community Cloud Deployment

1. Push the branch you intend to deploy to GitHub.
2. In Streamlit Community Cloud, set the entry point to `app.py`.
3. Add `GROQ_API_KEY = "your_groq_api_key"` under **Settings → Secrets**.
4. Ensure Python `3.11+` is selected in app settings.

---

## ⚠️ Known Limitations

- Company web verification relies on up to 3 DuckDuckGo search snippets and does not independently certify employer legitimacy.
- Risk scores (`0–100`) reflect detected heuristic/LLM signals, not scam probability.
- Deterministic evidence validation checks chunk availability, token/stem overlap, safety terms, and numeric claims; subtle semantic paraphrases or domain synonyms may still require human judgment.
- First-time dense retrieval with `sentence-transformers/all-MiniLM-L6-v2` requires downloading or caching the model (~90 MB); offline/constrained environments automatically fall back to `BM25 + TF-IDF RRF`.
- When Groq does not return token usage metadata on structured calls, token counts are reported as `unavailable` rather than estimated.
