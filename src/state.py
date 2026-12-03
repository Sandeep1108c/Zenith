"""
State and structured data models for the Zenith autonomous deep research graph.
"""
from typing import Annotated, Any, Dict, List, TypedDict
from langgraph.graph import add_messages
from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """Single search/crawled source item collected during a research hop."""

    query: str
    url: str
    title: str = ""
    content: str
    raw_excerpt: str = ""
    score: float = 0.0
    hop_depth: int = 0
    cached: bool = False
    domain: str = ""


class UnknownTerm(BaseModel):
    """Represents a knowledge gap or sub-topic requiring recursive investigation."""

    term: str
    search_query: str = ""
    context: str
    priority: int = Field(default=3, ge=1, le=5)
    source_hop: int = 0


class StructuredFinding(BaseModel):
    """Verified claim and supporting evidence extracted from source content."""

    claim: str
    evidence: str
    source_url: str
    source_title: str = ""
    category: str = "Technical"
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    hop_depth: int = 0


class TrajectoryStep(BaseModel):
    """Single execution step inside Zenith's LangGraph exploration trajectory."""

    step_id: int
    node: str
    depth: int
    action: str
    detail: str
    status: str = "success"
    confidence: float = 0.0
    cache_hits: int = 0
    results_count: int = 0
    backtracked: bool = False
    timestamp: str = ""


class VerificationReport(BaseModel):
    """Self-evaluation and critic output assessing evidence quality and completeness."""

    overall_confidence: str = "high"
    confidence_score: float = Field(default=0.85, ge=0.0, le=1.0)
    completeness_score: float = Field(default=0.85, ge=0.0, le=1.0)
    data_quality_score: int = Field(default=8, ge=1, le=10)
    verified_claims_count: int = 0
    sources_count: int = 0
    conflicts_found: List[Dict[str, str]] = Field(default_factory=list)
    knowledge_gaps_remaining: List[str] = Field(default_factory=list)
    key_takeaways: List[str] = Field(default_factory=list)


class ZenithState(TypedDict):
    """LangGraph cyclic state machine schema for Zenith."""

    # Query tracking
    original_query: str
    current_query: str
    sub_queries: List[str]

    # Current-hop and accumulated evidence
    search_results: List[SearchResult]
    all_search_results: List[SearchResult]
    structured_findings: List[StructuredFinding]

    # Frontier queue & loop guards
    unknown_terms: List[UnknownTerm]
    visited_terms: List[str]
    backtrack_log: List[str]

    # Recursion & execution safety boundaries
    depth: int
    max_depth: int
    step_count: int
    max_steps: int

    # Search configuration
    search_depth_mode: str
    include_domains: List[str]
    exclude_domains: List[str]
    use_cache: bool

    # Synthesis & self-evaluation
    analysis: str
    all_analyses: List[str]
    verification: Dict[str, Any]
    final_report: str
    structured_brief: Dict[str, Any]

    # Telemetry & trajectory
    trajectory: List[Dict[str, Any]]
    cache_stats: Dict[str, int]
    hop_utility_score: float

    # LangGraph message history
    messages: Annotated[List[Any], add_messages]
