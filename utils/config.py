import time
from typing import Dict, Any
from state import LectureState, PipelineMetrics

def init_metrics(state: LectureState) -> PipelineMetrics:
    m = state.get("metrics")
    if m and isinstance(m, dict):
        copied = dict(m)
        copied["node_timings"] = dict(m.get("node_timings") or {})
        copied["errors_logged"] = list(m.get("errors_logged") or [])
        return copied
    return {
        "total_execution_time": 0.0,
        "node_timings": {},
        "gemini_api_calls": 0,
        "vision_api_calls": 0,
        "transcript_segments": 0,
        "number_of_chunks": 0,
        "visual_cues_detected": 0,
        "frames_processed": 0,
        "estimated_token_usage": 0,
        "errors_logged": []
    }

def print_node_header(node_name: str, input_desc: str, api_calls: str, output_desc: str, duration: float):
    print("\n" + "="*70)
    print(f" NODE EXECUTION: {node_name}")
    print("="*70)
    print(f" Input Received  : {input_desc}")
    print(f" API Calls Made  : {api_calls}")
    print(f" Output Generated: {output_desc}")
    print(f" Processing Time : {duration:.4f} seconds")
    print("="*70)

def log_workflow_state(node_name: str, state: LectureState, updates: Dict[str, Any]):
    merged_state = {**state, **updates}
    print("\n" + "="*50)
    print(f">>> WORKFLOW STATE AFTER NODE: {node_name}")
    print(f"  - Video Source        : {merged_state.get('video_source')}")
    print(f"  - Transcript (raw)    : {len(merged_state.get('raw_transcript', []))} segments")
    print(f"  - Clean Transcript    : {len(merged_state.get('cleaned_transcript', []))} segments")
    print(f"  - Chunks              : {len(merged_state.get('chunks', []))} chunks")
    print(f"  - Visual Descriptions : {len(merged_state.get('visual_descriptions', []))} items")
    print(f"  - Fused Content       : {len(merged_state.get('fused_chunks', []))} fused chunks")
    print(f"  - Local Summaries     : {len(merged_state.get('local_summaries', []))} summaries")
    
    gsum = merged_state.get('global_summary', {})
    if gsum and isinstance(gsum, dict):
        summary_len = len(gsum.get('structured_summary', ''))
        notes_count = len(gsum.get('study_notes', []))
        print(f"  - Global Summary      : Structured summary len: {summary_len}, Study notes: {notes_count}")
    else:
        print(f"  - Global Summary      : None")
    print("="*50 + "\n")

