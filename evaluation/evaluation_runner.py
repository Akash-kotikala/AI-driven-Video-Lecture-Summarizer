import time
from typing import Dict, Any
from state import LectureState
from utils.config import init_metrics, print_node_header, log_workflow_state
from evaluation.geval_evaluator import run_geval_evaluation
from evaluation.bertscore_evaluator import run_bertscore_evaluation

def evaluation_node(state: LectureState) -> Dict[str, Any]:
    """
    LangGraph node that runs G-Eval and BERTScore evaluation metrics.
    Executes after FAIVNode.
    """
    t0 = time.time()
    metrics = init_metrics(state)
    executed = list(state.get("executed_nodes", []))
    executed.append("EvaluationNode")

    gsum = state.get("global_summary", {})
    summary_text = gsum.get("structured_summary", "")
    notes = gsum.get("study_notes", [])
    
    # 1. Clean Transcript as String Context
    cleaned_transcript = state.get("cleaned_transcript", [])
    transcript_text = " ".join([seg["text"] for seg in cleaned_transcript])

    # 2. Extract Slide details Context
    visual_descriptions = state.get("visual_descriptions", [])
    visual_text = " ".join([vd["description"] for vd in visual_descriptions])

    # 3. Retrieve FAIV evidence mapping logs
    faiv_report = state.get("faiv_report", {})
    faiv_evidence = faiv_report.get("evidence_mapping", [])

    # 4. G-Eval Quality Execution
    geval_results = run_geval_evaluation(
        summary=summary_text,
        notes=notes,
        transcript=transcript_text,
        visual_info=visual_text,
        faiv_evidence=faiv_evidence
    )

    # 5. BERTScore Semantic Similarity Execution
    candidate = summary_text + "\n" + "\n".join([f"- {n}" for n in notes])
    
    reference = state.get("reference_notes") or ""
    reference = reference.strip()
    
    # Fallback to transcript text if no human reference notes are provided in UI
    if not reference:
        reference = transcript_text

    bert_results = run_bertscore_evaluation(candidate=candidate, reference=reference)

    # Compile Evaluation Report
    report = {**geval_results, **bert_results}

    duration = time.time() - t0
    metrics["node_timings"]["EvaluationNode"] = round(duration, 4)

    input_desc = "Generated summary & study notes vs source contexts"
    api_desc = "LLM evaluation API & local AutoModel embedding encoder"
    output_desc = f"G-Eval: {report.get('overall_score')}/5.0 | BERTScore F1: {report.get('bert_f1')}"
    print_node_header("EvaluationNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "evaluation_report": report,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("EvaluationNode", state, res_dict)
    return res_dict
