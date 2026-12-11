import time
import threading
from typing import Dict, Any, List
from state import LectureState, VisualCue
from utils.config import init_metrics, print_node_header, log_workflow_state

REFERENCE_VISUAL_PHRASES = [
    "look at this graph",
    "this diagram",
    "this equation",
    "shown on the slide",
    "this figure",
    "observe the chart"
]

SIMILARITY_THRESHOLD = 0.35
_EMBEDDING_MODEL = None
_EMBEDDING_LOCK = threading.Lock()

def get_embedding_model():
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is not None and _EMBEDDING_MODEL is not False:
        return _EMBEDDING_MODEL

    with _EMBEDDING_LOCK:
        if _EMBEDDING_MODEL is not None and _EMBEDDING_MODEL is not False:
            return _EMBEDDING_MODEL
        try:
            from sentence_transformers import SentenceTransformer
            try:
                _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            except Exception:
                _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
            return _EMBEDDING_MODEL
        except Exception as e:
            print(f"[VisualCueNode Warning] Failed to load sentence-transformers: {e}")
            return None

def visual_cue_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)

    chunks = state.get("chunks", [])
    executed = list(state.get("executed_nodes", []))
    executed.append("VisualCueNode")

    visual_cues: List[VisualCue] = []
    model = get_embedding_model()

    if model:
        try:
            from sentence_transformers import util
            ref_embeddings = model.encode(REFERENCE_VISUAL_PHRASES, convert_to_tensor=True)

            for chunk in chunks:
                chunk_text = chunk["text"]
                chunk_id = chunk["chunk_id"]
                timestamp = round((chunk["start"] + chunk["end"]) / 2.0, 2)

                chunk_embedding = model.encode(chunk_text, convert_to_tensor=True)
                cosine_scores = util.cos_sim(chunk_embedding, ref_embeddings)[0]

                best_score = float(-1.0)
                best_phrase = ""

                for idx, score in enumerate(cosine_scores):
                    s_val = float(score.item())
                    if s_val > best_score:
                        best_score = s_val
                        best_phrase = REFERENCE_VISUAL_PHRASES[idx]

                print(f"[VisualCueNode Debug] Chunk #{chunk_id} (t={timestamp}s) best match: '{best_phrase}' | Cosine Similarity Score: {best_score:.4f} (Threshold: {SIMILARITY_THRESHOLD})")

                if best_score >= SIMILARITY_THRESHOLD:
                    visual_cues.append({
                        "timestamp": timestamp,
                        "cue_text": f"{best_phrase} (sim: {best_score:.2f})",
                        "chunk_id": chunk_id
                    })

        except Exception as ex:
            err_msg = f"VisualCueNode sentence-transformers processing error: {ex}"
            metrics["errors_logged"].append(err_msg)
            print(f"[VisualCueNode Error] {err_msg}")
    
    # Fallback to phrase matching if model is unavailable
    if not model:
        print("[VisualCueNode Warning] sentence-transformers model not loaded. Using local phrase matcher.")
        for chunk in chunks:
            chunk_text_lower = chunk["text"].lower()
            matched_phrases = [p for p in REFERENCE_VISUAL_PHRASES if p in chunk_text_lower or any(k in chunk_text_lower for k in ["look at", "graph", "diagram", "slide", "figure", "chart"])]
            if matched_phrases:
                timestamp = round((chunk["start"] + chunk["end"]) / 2.0, 2)
                visual_cues.append({
                    "timestamp": timestamp,
                    "cue_text": ", ".join(set(matched_phrases)),
                    "chunk_id": chunk["chunk_id"]
                })

    duration = time.time() - t0

    metrics["visual_cues_detected"] = len(visual_cues)
    metrics["node_timings"]["VisualCueNode"] = round(duration, 4)

    input_desc = f"{len(chunks)} transcript chunks"
    api_desc = "None (Local sentence-transformers all-MiniLM-L6-v2)"
    output_desc = f"{len(visual_cues)} visual cues detected at timestamps {[c['timestamp'] for c in visual_cues]}"
    print_node_header("VisualCueNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "visual_cues": visual_cues,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("VisualCueNode", state, res_dict)
    return res_dict
