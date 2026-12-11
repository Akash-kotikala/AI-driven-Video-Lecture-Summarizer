from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class SummarizeRequest(BaseModel):
    video_source: str = Field(
        ...,
        description="YouTube URL, 11-character YouTube video ID, or local server file path.",
        examples=["https://www.youtube.com/watch?v=1j0X9QMF--M"],
    )
    reference_notes: Optional[str] = Field(
        default=None,
        description="Optional human reference notes for BERTScore evaluation.",
    )

    @field_validator("video_source")
    @classmethod
    def validate_video_source(cls, v: str) -> str:
        cleaned = v.strip().strip('"\'')
        if not cleaned:
            raise ValueError("video_source must not be empty.")
        return cleaned


class HealthResponse(BaseModel):
    status: str
    llm_ready: bool
    providers: Dict[str, bool]
    graph_ready: bool
    auth_enabled: bool


class SummarizeResponse(BaseModel):
    video_source: str
    global_summary: Dict[str, Any]
    local_summaries: List[Dict[str, Any]]
    faiv_report: Dict[str, Any]
    evaluation_report: Dict[str, Any]
    executed_nodes: List[str]
    skipped_nodes: List[str]
    metrics: Dict[str, Any]


class ExportRequest(BaseModel):
    global_summary: Dict[str, Any] = Field(
        ...,
        description="The global_summary object returned by /api/v1/summarize.",
    )
