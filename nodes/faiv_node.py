import re
import time
import threading
from typing import Dict, Any, List
from state import LectureState
from utils.config import init_metrics, print_node_header, log_workflow_state

DEFAULT_VERIFICATION_THRESHOLD = 0.65

METADATA_LINE_PREFIXES = (
    "user safety:", "safety rating:", "safety:", "model:", "provider:",
    "status:", "token usage:", "token:", "chunk:", "segment:", "note:", "tip:"
)

def format_seconds_to_mmss(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"

def extract_summary_statements(summary_text: str) -> List[str]:
    if not summary_text or not summary_text.strip():
        return []

    lines = summary_text.split("\n")
    statements: List[str] = []

    for line in lines:
        raw_line = line.strip()
        if (
            not raw_line 
            or raw_line.startswith("#") 
            or raw_line.endswith(":") 
            or raw_line.startswith("===") 
            or (raw_line.startswith("(") and raw_line.endswith(")"))
            or raw_line.lower().startswith(METADATA_LINE_PREFIXES)
        ):
            continue

        cleaned_line = re.sub(r"^[-*•]\s*", "", raw_line)
        cleaned_line = re.sub(r"^\d+\.\s*", "", cleaned_line).strip()

        if not cleaned_line or len(cleaned_line) < 20:
            continue

        raw_sentences = re.split(r"(?<=[.!?])\s+", cleaned_line)
        for s in raw_sentences:
            s_clean = s.strip()
            if len(s_clean) >= 20 and len(s_clean.split()) >= 4:
                if not s_clean.lower().startswith(METADATA_LINE_PREFIXES):
                    statements.append(s_clean)

    return statements

_FAIV_EMBEDDING_MODEL = None
_FAIV_EMBEDDING_LOCK = threading.Lock()

def get_faiv_embedding_model():
    global _FAIV_EMBEDDING_MODEL
    if _FAIV_EMBEDDING_MODEL is not None:
        return _FAIV_EMBEDDING_MODEL

    with _FAIV_EMBEDDING_LOCK:
        if _FAIV_EMBEDDING_MODEL is not None:
            return _FAIV_EMBEDDING_MODEL
        try:
            from sentence_transformers import SentenceTransformer
            try:
                _FAIV_EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            except Exception:
                _FAIV_EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
            return _FAIV_EMBEDDING_MODEL
        except Exception as e:
            print(f"[FAIV Checker Warning] Failed to load embedding model: {e}")
            return None

def faiv_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)
    executed = list(state.get("executed_nodes", []))
    executed.append("FAIVNode")

    model = get_faiv_embedding_model()
    global_summary = state.get("global_summary", {})
    structured_summary = global_summary.get("structured_summary", "")
    chunks = state.get("chunks", [])
    visual_descriptions = state.get("visual_descriptions", [])

    statements = extract_summary_statements(structured_summary)

    if not statements or not chunks or not model:
        report = {
            "total_statements": len(statements),
            "supported_statements": 0,
            "statements_needing_review": len(statements),
            "evidence_mapping": [],
            "status": "Skipped"
        }
    else:
        # Build evidence pool from transcript chunks and visual descriptions
        evidence_texts = [c["text"] for c in chunks]
        evidence_metadata = [
            {"start": c["start"], "end": c["end"], "text": c["text"], "chunk_id": c["chunk_id"]}
            for c in chunks
        ]

        for vd in visual_descriptions:
            evidence_texts.append(vd["description"])
            t_val = vd["timestamp"]
            evidence_metadata.append({
                "start": t_val,
                "end": t_val,
                "text": vd["description"],
                "chunk_id": vd["chunk_id"]
            })

        from sentence_transformers import util
        evidence_embeddings = model.encode(evidence_texts, convert_to_tensor=True)

        evidence_mapping: List[Dict[str, Any]] = []
        supported_count = 0
        needing_review_count = 0

        for statement in statements:
            stmt_embedding = model.encode(statement, convert_to_tensor=True)
            scores = util.cos_sim(stmt_embedding, evidence_embeddings)[0]

            best_score = float(-1.0)
            best_idx = 0

            for idx, score in enumerate(scores):
                s_val = float(score.item())
                if s_val > best_score:
                    best_score = s_val
                    best_idx = idx

            best_evidence = evidence_metadata[best_idx]
            start_ts = format_seconds_to_mmss(best_evidence["start"])
            end_ts = format_seconds_to_mmss(best_evidence["end"])
            ts_range = f"{start_ts} - {end_ts}" if start_ts != end_ts else start_ts

            is_supported = best_score >= DEFAULT_VERIFICATION_THRESHOLD
            status_label = "SUPPORTED" if is_supported else "NEEDS REVIEW"

            if is_supported:
                supported_count += 1
            else:
                needing_review_count += 1

            evidence_mapping.append({
                "sentence": statement,
                "supporting_timestamp": ts_range,
                "supporting_evidence": best_evidence["text"],
                "verification": status_label,
                "similarity_score": round(best_score, 4)
            })

        report = {
            "total_statements": len(statements),
            "supported_statements": supported_count,
            "statements_needing_review": needing_review_count,
            "evidence_mapping": evidence_mapping,
            "status": "Completed"
        }

    duration = time.time() - t0
    metrics["node_timings"]["FAIVNode"] = round(duration, 4)

    input_desc = f"{len(statements)} statements to verify"
    api_desc = "None (Local sentence-transformers cosine evaluation)"
    output_desc = f"FAIV verification report with status {report['status']}"
    print_node_header("FAIVNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "faiv_report": report,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("FAIVNode", state, res_dict)
    return res_dict
