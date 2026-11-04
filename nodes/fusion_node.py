import time
from typing import Dict, Any, List
from state import LectureState, FusedChunk
from utils.config import init_metrics, print_node_header, log_workflow_state

def fusion_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)

    chunks = state.get("chunks", [])
    descriptions = state.get("visual_descriptions", [])
    executed = list(state.get("executed_nodes", []))
    executed.append("FusionNode")

    skipped = list(state.get("skipped_nodes", []))
    cues = state.get("visual_cues", [])
    if len(cues) == 0 and "VisionNode" not in skipped:
        skipped.append("VisionNode")

    desc_map: Dict[int, List[str]] = {}
    for d in descriptions:
        cid = d["chunk_id"]
        desc_map.setdefault(cid, []).append(d["description"])

    fused_chunks: List[FusedChunk] = []
    for c in chunks:
        cid = c["chunk_id"]
        v_info = "\n".join(desc_map[cid]) if cid in desc_map else None
        fused_chunks.append({
            "chunk_id": cid,
            "start": c["start"],
            "end": c["end"],
            "text": c["text"],
            "visual_info": v_info
        })

    duration = time.time() - t0

    metrics["node_timings"]["FusionNode"] = round(duration, 4)

    input_desc = f"{len(chunks)} transcript chunks + {len(descriptions)} visual descriptions"
    api_desc = "None (Timestamp alignment merger)"
    output_desc = f"{len(fused_chunks)} fused chunks"
    print_node_header("FusionNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "fused_chunks": fused_chunks,
        "executed_nodes": executed,
        "skipped_nodes": skipped,
        "metrics": metrics
    }
    log_workflow_state("FusionNode", state, res_dict)
    return res_dict
