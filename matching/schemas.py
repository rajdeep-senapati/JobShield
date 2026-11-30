from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


ConfidenceLevel = Literal["high", "medium", "low", "unverified"]
ValidationStatus = Literal[
    "verified",
    "partially_verified",
    "unverified",
    "insufficient_evidence",
]


class StrengthItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    point: str = Field(description="Clear strength matching the role")
    evidence: str = Field(
        default="",
        description="Exact quote or concrete proof from the retrieved resume chunks",
    )
    supporting_evidence: str = Field(
        default="",
        description="Traceable supporting text from the retrieved resume chunk",
    )
    chunk_id: str = Field(
        default="",
        description="Source chunk ID (e.g., chunk_001) supporting this strength",
    )
    evidence_confidence: ConfidenceLevel = Field(
        default="unverified",
        description="Deterministic confidence level based on retrieved evidence",
    )
    validation_status: ValidationStatus = Field(
        default="unverified",
        description="Evidence validation status for this strength",
    )
    related_job_requirement: str = Field(
        default="",
        description="Job requirement addressed by this strength",
    )

    @model_validator(mode="after")
    def sync_evidence_fields(self) -> "StrengthItem":
        if not self.supporting_evidence and self.evidence:
            self.supporting_evidence = self.evidence
        elif not self.evidence and self.supporting_evidence:
            self.evidence = self.supporting_evidence
        return self


class GapItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    point: str = Field(description="Missing skill or experience gap")
    job_requirement: str = Field(
        default="",
        description="Specific requirement from the job description",
    )
    related_job_requirement: str = Field(
        default="",
        description="Related job requirement from the job description",
    )
    chunk_id: str = Field(
        default="",
        description="Closest checked chunk ID if partially referenced, else empty",
    )
    supporting_evidence: str = Field(
        default="No supporting evidence found in retrieved resume chunks.",
        description="Observed context or explicit statement that evidence was not found",
    )
    evidence_confidence: ConfidenceLevel = Field(default="unverified")
    validation_status: Literal[
        "verified",
        "partially_verified",
        "unverified",
        "insufficient_evidence",
        "not_found_in_resume",
    ] = Field(default="not_found_in_resume")

    @model_validator(mode="after")
    def sync_requirement_fields(self) -> "GapItem":
        if not self.related_job_requirement and self.job_requirement:
            self.related_job_requirement = self.job_requirement
        elif not self.job_requirement and self.related_job_requirement:
            self.job_requirement = self.related_job_requirement
        return self


class RecommendationItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    recommendation: str = Field(
        description="Actionable resume improvement grounded in retrieved resume evidence"
    )
    supporting_evidence: str = Field(
        default="",
        description="Exact or closely matched evidence from the retrieved resume chunk",
    )
    chunk_id: str = Field(
        default="",
        description="Source chunk ID backing this recommendation",
    )
    evidence_confidence: ConfidenceLevel = Field(default="unverified")
    validation_status: ValidationStatus = Field(default="unverified")
    related_job_requirement: str = Field(
        default="",
        description="Job requirement this recommendation addresses",
    )


class WebSource(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_title: str = Field(default="")
    source_url: str = Field(default="")
    evidence_snippet: str = Field(default="")
    verification_status: Literal["retrieved", "unavailable", "unverified"] = Field(
        default="retrieved"
    )


class WebVerificationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    company_name: str = Field(default="")
    verification_status: Literal[
        "sources_found",
        "could_not_verify",
        "skipped",
        "error",
    ] = Field(default="skipped")
    summary: str = Field(default="")
    sources: List[WebSource] = Field(default_factory=list)
    disclaimer: str = Field(
        default=(
            "Search snippets are informational references only and do not "
            "independently verify employer legitimacy."
        )
    )


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    section: str = "General"
    text: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    tfidf_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    retrieval_method: str = "bm25+tfidf+rrf"


class EvidenceValidationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    is_sufficient: bool = False
    has_relevant_chunks: bool = False
    retrieved_chunk_count: int = 0
    supported_recommendations_count: int = 0
    total_recommendations_count: int = 0
    evidence_coverage: float = 0.0
    unsupported_claims: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    insufficient_evidence_warning: str = ""
    requires_critic_review: bool = False
    validation_status: Literal[
        "passed",
        "needs_critic_review",
        "insufficient_evidence",
    ] = "insufficient_evidence"


class ReasoningOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    match_score: int = Field(
        ge=0, le=100, description="ATS & role fit score from 0 to 100"
    )
    match_summary: str = Field(
        description="2-3 sentence executive summary of candidate fit"
    )
    strengths: List[StrengthItem] = Field(default_factory=list)
    gaps: List[GapItem] = Field(default_factory=list)
    why_this_matches: List[str] = Field(default_factory=list)
    recommendations: List[RecommendationItem] = Field(default_factory=list)
    resume_improvements: List[str] = Field(default_factory=list)
    things_to_consider: List[str] = Field(default_factory=list)
    evidence_status: Literal[
        "verified",
        "partially_verified",
        "insufficient_evidence",
        "unverified",
    ] = Field(default="unverified")
    insufficient_evidence_warning: str = Field(default="")
    validation_warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def sync_recommendations_and_improvements(self) -> "ReasoningOutput":
        if self.recommendations and not self.resume_improvements:
            self.resume_improvements = [
                item.recommendation
                for item in self.recommendations
                if item.recommendation.strip()
            ]
        elif self.resume_improvements and not self.recommendations:
            self.recommendations = [
                RecommendationItem(recommendation=text)
                for text in self.resume_improvements
                if str(text).strip()
            ]
        return self


def normalize_reasoning_dict(reasoning: Dict[str, Any]) -> Dict[str, Any]:
    """Validates and normalizes a reasoning dict while preserving extra metadata keys."""
    extra_keys = {k: v for k, v in reasoning.items() if str(k).startswith("_")}
    validated = ReasoningOutput.model_validate(reasoning)
    normalized = validated.model_dump()
    normalized.update(extra_keys)
    return normalized
