import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional
from fastapi import HTTPException, UploadFile, status
from api_keys.loader import has_any_llm_key, load_api_keys
from graph import get_lecture_summarizer_graph
from state import LectureState, PipelineMetrics

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
ALLOWED_MEDIA_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".mp3", ".wav", ".m4a"}


def build_initial_state(video_source: str, reference_notes: Optional[str] = None) -> LectureState:
    initial_metrics: PipelineMetrics = {
        "total_execution_time": 0.0,
        "node_timings": {},
        "gemini_api_calls": 0,
        "vision_api_calls": 0,
        "transcript_segments": 0,
        "number_of_chunks": 0,
        "visual_cues_detected": 0,
        "frames_processed": 0,
        "estimated_token_usage": 0,
        "errors_logged": [],
    }
    return {
        "video_source": video_source,
        "raw_transcript": [],
        "cleaned_transcript": [],
        "chunks": [],
        "visual_cues": [],
        "visual_descriptions": [],
        "fused_chunks": [],
        "local_summaries": [],
        "global_summary": {},
        "faiv_report": {},
        "evaluation_report": {},
        "reference_notes": reference_notes,
        "executed_nodes": [],
        "skipped_nodes": [],
        "metrics": initial_metrics,
        "error": None,
    }


def extract_response_payload(final_state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "video_source": final_state.get("video_source", ""),
        "global_summary": final_state.get("global_summary", {}),
        "local_summaries": final_state.get("local_summaries", []),
        "faiv_report": final_state.get("faiv_report", {}),
        "evaluation_report": final_state.get("evaluation_report", {}),
        "executed_nodes": final_state.get("executed_nodes", []),
        "skipped_nodes": final_state.get("skipped_nodes", []),
        "metrics": final_state.get("metrics", {}),
    }


def run_summarization_pipeline(
    video_source: str,
    reference_notes: Optional[str] = None,
) -> Dict[str, Any]:
    load_api_keys()
    if not has_any_llm_key():
        raise ValueError(
            "No valid LLM API key configured. Add a key in api_keys/.env or environment variables."
        )

    initial_state = build_initial_state(video_source=video_source, reference_notes=reference_notes)
    graph = get_lecture_summarizer_graph()
    final_state = graph.invoke(initial_state)
    return extract_response_payload(final_state)


async def save_upload_to_temp(upload: UploadFile) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    raw_name = Path(upload.filename or "lecture.mp4").name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported media file type '{ext}'. Allowed: {sorted(ALLOWED_MEDIA_EXTENSIONS)}",
        )

    max_mb = int(os.getenv("MAX_UPLOAD_MB", "500"))
    max_bytes = max_mb * 1024 * 1024
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_name}"

    total_bytes = 0
    chunk_size = 1024 * 1024
    try:
        with open(dest, "wb") as out_f:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Uploaded file exceeds MAX_UPLOAD_MB limit ({max_mb} MB).",
                    )
                out_f.write(chunk)
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if total_bytes == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    return dest
