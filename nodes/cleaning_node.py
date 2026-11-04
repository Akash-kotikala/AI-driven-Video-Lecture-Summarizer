import re
import time
from typing import Dict, Any, List
from state import LectureState, TranscriptSegment
from utils.config import init_metrics, print_node_header, log_workflow_state

FILLER_WORDS_PATTERN = re.compile(
    r"\b(um+|uh+|like|you know|sort of|kind of|basically|actually|right|i mean)\b",
    re.IGNORECASE
)

def cleaning_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)

    raw = state.get("raw_transcript", [])
    if not raw:
        err_msg = "Empty Transcript Error: CleaningNode received an empty raw transcript."
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    executed = list(state.get("executed_nodes", []))
    executed.append("CleaningNode")

    cleaned_segments: List[TranscriptSegment] = []
    seen_texts = set()

    for seg in raw:
        text = seg["text"]
        cleaned_text = FILLER_WORDS_PATTERN.sub("", text)
        cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
        
        if cleaned_text and cleaned_text.lower() not in seen_texts:
            cleaned_segments.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": cleaned_text
            })
            seen_texts.add(cleaned_text.lower())
            if len(seen_texts) > 5:
                seen_texts.pop()
        elif not cleaned_text:
            cleaned_segments.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip()
            })

    if not cleaned_segments:
        err_msg = "Cleaning Failure: Cleaned transcript is empty after normalization."
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    duration = time.time() - t0
    metrics["node_timings"]["CleaningNode"] = round(duration, 4)

    input_desc = f"{len(raw)} raw transcript segments"
    api_desc = "None (Local rule-based text normalizer)"
    output_desc = f"{len(cleaned_segments)} cleaned segments (timestamps strictly preserved)"
    print_node_header("CleaningNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "cleaned_transcript": cleaned_segments,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("CleaningNode", state, res_dict)
    return res_dict
