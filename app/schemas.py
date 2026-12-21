"""Pydantic v2 request/response schemas for DocuMind RAG."""

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10, max_length=200_000)
    source: str = Field(default="manual", max_length=200)


class DocumentSummary(BaseModel):
    id: int
    title: str
    source: str
    chunk_count: int
    created_at: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    mode: str = Field(default="hybrid", pattern="^(hybrid|bm25|vector)$")


class Citation(BaseModel):
    citation_id: str
    document_id: int
    document_title: str
    heading: str
    chunk_index: int
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    quote: str


class QueryResponse(BaseModel):
    question: str
    mode: str
    answer: str
    provider: str
    citations: list[Citation]
    latency_ms: float


class EvalCaseResult(BaseModel):
    question: str
    expected_source: str
    retrieved_sources: list[str]
    hit_at_1: bool
    hit_at_3: bool
    reciprocal_rank: float
    has_citations: bool


class EvalReport(BaseModel):
    total_cases: int
    hit_at_1: float
    hit_at_3: float
    mrr: float
    citation_coverage: float
    cases: list[EvalCaseResult]
