import time
from typing import Dict, Any, List
from state import LectureState, Chunk
from utils.config import init_metrics, print_node_header, log_workflow_state

def chunking_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)

    cleaned = state.get("cleaned_transcript", [])
    if not cleaned:
        err_msg = "Empty Transcript Error: ChunkingNode received an empty cleaned transcript."
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    executed = list(state.get("executed_nodes", []))
    executed.append("ChunkingNode")

    TARGET_DURATION = 60.0
    chunks: List[Chunk] = []

    current_texts = []
    current_start = cleaned[0]["start"]
    current_end = cleaned[0]["end"]
    chunk_id = 0

    for seg in cleaned:
        if not current_texts:
            current_start = seg["start"]
            current_end = seg["end"]
            current_texts.append(seg["text"])
        else:
            duration = seg["end"] - current_start
            if duration >= TARGET_DURATION and seg["text"].endswith((".", "?", "!")):
                current_texts.append(seg["text"])
                current_end = seg["end"]
                chunks.append({
                    "chunk_id": chunk_id,
                    "start": current_start,
                    "end": current_end,
                    "text": " ".join(current_texts)
                })
                chunk_id += 1
                current_texts = []
            else:
                current_texts.append(seg["text"])
                current_end = seg["end"]

    if current_texts:
        chunks.append({
            "chunk_id": chunk_id,
            "start": current_start,
            "end": current_end,
            "text": " ".join(current_texts)
        })

    duration = time.time() - t0

    metrics["number_of_chunks"] = len(chunks)
    metrics["node_timings"]["ChunkingNode"] = round(duration, 4)

    input_desc = f"{len(cleaned)} cleaned transcript segments"
    api_desc = "None (Timestamp-aware sentence chunker)"
    output_desc = f"{len(chunks)} semantic chunks"
    print_node_header("ChunkingNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "chunks": chunks,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("ChunkingNode", state, res_dict)
    return res_dict
