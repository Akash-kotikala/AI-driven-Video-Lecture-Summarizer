from typing import List, Dict, Any, Optional, TypedDict

class TranscriptSegment(TypedDict):
    start: float
    end: float
    text: str

class Chunk(TypedDict):
    chunk_id: int
    start: float
    end: float
    text: str

class VisualCue(TypedDict):
    timestamp: float
    cue_text: str
    chunk_id: int

class VisualDescription(TypedDict):
    timestamp: float
    description: str
    chunk_id: int

class FusedChunk(TypedDict):
    chunk_id: int
    start: float
    end: float
    text: str
    visual_info: Optional[str]

class LocalSummary(TypedDict):
    chunk_id: int
    key_concepts: List[str]
    important_explanation: str
    technical_definitions: List[str]

class GlobalSummary(TypedDict, total=False):
    structured_summary: str
    key_concepts: List[str]
    study_notes: List[str]
    analogy: Optional[str]

class PipelineMetrics(TypedDict):
    total_execution_time: float
    node_timings: Dict[str, float]
    gemini_api_calls: int
    vision_api_calls: int
    transcript_segments: int
    number_of_chunks: int
    visual_cues_detected: int
    frames_processed: int
    estimated_token_usage: int
    errors_logged: List[str]

class LectureState(TypedDict):
    video_source: str
    raw_transcript: List[TranscriptSegment]
    cleaned_transcript: List[TranscriptSegment]
    chunks: List[Chunk]
    visual_cues: List[VisualCue]
    visual_descriptions: List[VisualDescription]
    fused_chunks: List[FusedChunk]
    local_summaries: List[LocalSummary]
    global_summary: GlobalSummary
    faiv_report: Dict[str, Any]
    evaluation_report: Dict[str, Any]
    reference_notes: Optional[str]
    executed_nodes: List[str]
    skipped_nodes: List[str]
    metrics: PipelineMetrics
    error: Optional[str]
