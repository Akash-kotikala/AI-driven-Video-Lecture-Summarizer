from langgraph.graph import StateGraph, START, END
from state import LectureState
from nodes.transcript_node import transcript_node
from nodes.cleaning_node import cleaning_node
from nodes.chunking_node import chunking_node
from nodes.visual_cue_node import visual_cue_node
from nodes.vision_node import vision_node
from nodes.fusion_node import fusion_node
from nodes.local_summary_node import local_summary_node
from nodes.global_summary_node import global_summary_node
from nodes.faiv_node import faiv_node
from evaluation.evaluation_runner import evaluation_node

def should_run_vision(state: LectureState) -> str:
    cues = state.get("visual_cues", [])
    if len(cues) > 0:
        print("\n--- CONDITIONAL ROUTING: Visual cues detected -> Routing to VisionNode ---")
        return "VisionNode"
    else:
        print("\n--- CONDITIONAL ROUTING: No visual cues detected -> Skipping VisionNode, routing directly to FusionNode ---")
        skipped = list(state.get("skipped_nodes", []))
        if "VisionNode" not in skipped:
            skipped.append("VisionNode")
            state["skipped_nodes"] = skipped
        return "FusionNode"

def create_lecture_summarizer_graph():
    workflow = StateGraph(LectureState)

    # 1. Register exactly the 10 workflow nodes (9 processing + 1 evaluation)
    workflow.add_node("TranscriptNode", transcript_node)
    workflow.add_node("CleaningNode", cleaning_node)
    workflow.add_node("ChunkingNode", chunking_node)
    workflow.add_node("VisualCueNode", visual_cue_node)
    workflow.add_node("VisionNode", vision_node)
    workflow.add_node("FusionNode", fusion_node)
    workflow.add_node("LocalSummaryNode", local_summary_node)
    workflow.add_node("GlobalSummaryNode", global_summary_node)
    workflow.add_node("FAIVNode", faiv_node)
    workflow.add_node("EvaluationNode", evaluation_node)

    # 2. Add linear flow edges
    workflow.add_edge(START, "TranscriptNode")
    workflow.add_edge("TranscriptNode", "CleaningNode")
    workflow.add_edge("CleaningNode", "ChunkingNode")
    workflow.add_edge("ChunkingNode", "VisualCueNode")

    # 3. Add Conditional Edge
    workflow.add_conditional_edges(
        "VisualCueNode",
        should_run_vision,
        {
            "VisionNode": "VisionNode",
            "FusionNode": "FusionNode"
        }
    )

    workflow.add_edge("VisionNode", "FusionNode")
    workflow.add_edge("FusionNode", "LocalSummaryNode")
    workflow.add_edge("LocalSummaryNode", "GlobalSummaryNode")
    workflow.add_edge("GlobalSummaryNode", "FAIVNode")
    workflow.add_edge("FAIVNode", "EvaluationNode")
    workflow.add_edge("EvaluationNode", END)

    return workflow.compile()


_COMPILED_GRAPH = None


def get_lecture_summarizer_graph():
    """Return a cached compiled LangGraph workflow for server reuse."""
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = create_lecture_summarizer_graph()
    return _COMPILED_GRAPH
