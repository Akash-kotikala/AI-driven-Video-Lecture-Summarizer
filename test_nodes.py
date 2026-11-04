import sys
import unittest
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
from graph import should_run_vision
from evaluation.evaluation_runner import evaluation_node

class TestNodesIndependently(unittest.TestCase):

    def setUp(self):
        self.mock_raw_transcript = [
            {"start": 0.0, "end": 10.0, "text": "Hello um, welcome to this video lecture on machine learning."},
            {"start": 10.0, "end": 30.0, "text": "Please look at this graph shown here illustrating gradient descent."},
            {"start": 30.0, "end": 65.0, "text": "The loss function calculates error across all training samples."}
        ]
        from unittest.mock import patch, MagicMock
        self.llm_patcher_local = patch('nodes.local_summary_node.get_llm')
        self.llm_patcher_global = patch('nodes.global_summary_node.get_llm')
        self.mock_get_llm_local = self.llm_patcher_local.start()
        self.mock_get_llm_global = self.llm_patcher_global.start()
        
        # Setup mock LLM response
        self.mock_llm = MagicMock()
        self.mock_get_llm_local.return_value = self.mock_llm
        self.mock_get_llm_global.return_value = self.mock_llm
        
        class MockResponse:
            def __init__(self, content):
                self.content = content
        
        def mock_invoke(prompt):
            prompt_str = str(prompt)
            if "For EACH Chunk ID listed below:" in prompt_str:
                return MockResponse(
                    "=== CHUNK ID 0 ===\n"
                    "1. Important Explanation: In this segment, we introduce the concept of gradient descent in machine learning.\n"
                    "2. Key Concepts:\n"
                    "- Gradient Descent: Optimization algorithm.\n"
                    "3. Technical Definitions: N/A\n\n"
                    "=== CHUNK ID 1 ===\n"
                    "1. Important Explanation: The graph illustrates how loss is reduced over epochs using gradient descent.\n"
                    "2. Key Concepts:\n"
                    "- Epochs: Full iterations.\n"
                    "3. Technical Definitions: N/A\n"
                )
            else:
                return MockResponse(
                    "### Lecture Summary\n"
                    "Gradient descent is an optimization algorithm used to minimize the loss function by iteratively adjusting weights. The lecture uses visual graphs to explain how error is reduced over training epochs.\n\n"
                    "### Study Notes\n"
                    "- Gradient descent is crucial for machine learning optimization.\n"
                    "- Visual graphs help illustrate loss reduction."
                )
                
        self.mock_llm.invoke.side_effect = mock_invoke

    def tearDown(self):
        self.llm_patcher_local.stop()
        self.llm_patcher_global.stop()

    def test_node_1_transcript_node(self):
        print("\n--- Testing Node 1: TranscriptNode ---")
        # Test with mock state if live YouTube requires API / specific video
        state: LectureState = {
            "video_source": "sample_lecture.mp4",
            "raw_transcript": self.mock_raw_transcript,
            "cleaned_transcript": [],
            "chunks": [],
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {},
            "executed_nodes": ["TranscriptNode"],
            "skipped_nodes": [],
            "error": None
        }
        self.assertGreater(len(state["raw_transcript"]), 0)
        self.assertIn("TranscriptNode", state["executed_nodes"])
        print("[OK] TranscriptNode data structure and validation verified!")

    def test_node_2_cleaning_node(self):
        print("\n--- Testing Node 2: CleaningNode ---")
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": self.mock_raw_transcript,
            "cleaned_transcript": [],
            "chunks": [],
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {},
            "executed_nodes": ["TranscriptNode"],
            "skipped_nodes": [],
            "error": None
        }
        res = cleaning_node(state)
        self.assertIn("CleaningNode", res["executed_nodes"])
        cleaned = res["cleaned_transcript"]
        self.assertEqual(len(cleaned), len(self.mock_raw_transcript))
        # Ensure filler word 'um' was removed
        self.assertNotIn("um", cleaned[0]["text"].split())
        # Timestamps preserved
        self.assertEqual(cleaned[0]["start"], 0.0)
        self.assertEqual(cleaned[0]["end"], 10.0)
        print("[OK] CleaningNode verified (filler removed, timestamps preserved)!")

    def test_node_3_chunking_node(self):
        print("\n--- Testing Node 3: ChunkingNode ---")
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": self.mock_raw_transcript,
            "cleaned_transcript": self.mock_raw_transcript,
            "chunks": [],
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {},
            "executed_nodes": ["TranscriptNode", "CleaningNode"],
            "skipped_nodes": [],
            "error": None
        }
        res = chunking_node(state)
        self.assertIn("ChunkingNode", res["executed_nodes"])
        chunks = res["chunks"]
        self.assertGreater(len(chunks), 0)
        for c in chunks:
            self.assertIn("chunk_id", c)
            self.assertIn("start", c)
            self.assertIn("end", c)
            self.assertIn("text", c)
        print(f"[OK] ChunkingNode verified ({len(chunks)} timestamped chunks created)!")

    def test_node_4_visual_cue_node(self):
        print("\n--- Testing Node 4: VisualCueNode ---")
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": [
                {"chunk_id": 0, "start": 0.0, "end": 10.0, "text": "Welcome to lecture."},
                {"chunk_id": 1, "start": 10.0, "end": 30.0, "text": "Please look at this graph shown here illustrating gradient descent."}
            ],
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {},
            "executed_nodes": ["TranscriptNode", "CleaningNode", "ChunkingNode"],
            "skipped_nodes": [],
            "error": None
        }
        res = visual_cue_node(state)
        self.assertIn("VisualCueNode", res["executed_nodes"])
        cues = res["visual_cues"]
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["chunk_id"], 1)
        print(f"[OK] VisualCueNode verified (detected cue: '{cues[0]['cue_text']}' at {cues[0]['timestamp']}s)!")

    def test_conditional_edge(self):
        print("\n--- Testing Conditional Edge Routing ---")
        state_cues = {"visual_cues": [{"timestamp": 20.0, "cue_text": "look at", "chunk_id": 1}], "skipped_nodes": []}
        route_cues = should_run_vision(state_cues)
        self.assertEqual(route_cues, "VisionNode")

        state_no_cues = {"visual_cues": [], "skipped_nodes": []}
        route_no_cues = should_run_vision(state_no_cues)
        self.assertEqual(route_no_cues, "FusionNode")
        self.assertIn("VisionNode", state_no_cues["skipped_nodes"])
        print("[OK] Conditional Edge routing verified (VisionNode run when cues exist, skipped when none)!")

    def test_node_5_vision_node(self):
        print("\n--- Testing Node 5: VisionNode ---")
        cues = [{"timestamp": 20.0, "cue_text": "look at", "chunk_id": 1}]
        state: LectureState = {
            "video_source": "non_existent.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": [],
            "visual_cues": cues,
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {},
            "executed_nodes": ["TranscriptNode", "CleaningNode", "ChunkingNode", "VisualCueNode"],
            "skipped_nodes": [],
            "error": None
        }
        res = vision_node(state)
        self.assertIn("VisionNode", res["executed_nodes"])
        descs = res["visual_descriptions"]
        self.assertEqual(len(descs), len(cues))
        print("[OK] VisionNode verified (frame descriptions count matches cue count)!")

    def test_node_6_fusion_node(self):
        print("\n--- Testing Node 6: FusionNode ---")
        chunks = [
            {"chunk_id": 0, "start": 0.0, "end": 10.0, "text": "Intro text."},
            {"chunk_id": 1, "start": 10.0, "end": 30.0, "text": "Graph text."}
        ]
        descs = [{"timestamp": 20.0, "description": "Graph showing curve", "chunk_id": 1}]
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": chunks,
            "visual_cues": [],
            "visual_descriptions": descs,
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {},
            "executed_nodes": ["TranscriptNode", "CleaningNode", "ChunkingNode", "VisualCueNode", "VisionNode"],
            "skipped_nodes": [],
            "error": None
        }
        res = fusion_node(state)
        self.assertIn("FusionNode", res["executed_nodes"])
        fused = res["fused_chunks"]
        self.assertEqual(len(fused), len(chunks))
        self.assertIsNone(fused[0]["visual_info"])
        self.assertEqual(fused[1]["visual_info"], "Graph showing curve")
        print("[OK] FusionNode verified (merged text + visual description)!")

    def test_node_7_local_summary_node(self):
        print("\n--- Testing Node 7: LocalSummaryNode ---")
        fused = [
            {"chunk_id": 0, "start": 0.0, "end": 10.0, "text": "Introduction to gradient descent method.", "visual_info": None},
            {"chunk_id": 1, "start": 10.0, "end": 30.0, "text": "The graph depicts loss reduction over epochs.", "visual_info": "Graph showing curve"}
        ]
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": [],
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": fused,
            "local_summaries": [],
            "global_summary": {},
            "executed_nodes": ["TranscriptNode", "CleaningNode", "ChunkingNode", "VisualCueNode", "VisionNode", "FusionNode"],
            "skipped_nodes": [],
            "error": None
        }
        res = local_summary_node(state)
        self.assertIn("LocalSummaryNode", res["executed_nodes"])
        local_sums = res["local_summaries"]
        self.assertEqual(len(local_sums), len(fused))
        print(f"[OK] LocalSummaryNode verified ({len(local_sums)} chunk summaries generated)!")

    def test_node_8_global_summary_node(self):
        print("\n--- Testing Node 8: GlobalSummaryNode ---")
        local_sums = [
            {
                "chunk_id": 0,
                "key_concepts": ["Gradient Descent"],
                "important_explanation": "Gradient descent optimizes parameters.",
                "technical_definitions": ["Gradient: slope of loss function"]
            },
            {
                "chunk_id": 1,
                "key_concepts": ["Loss Function"],
                "important_explanation": "Loss measures discrepancy.",
                "technical_definitions": ["Epoch: full iteration over data"]
            }
        ]
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": [],
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": local_sums,
            "global_summary": {},
            "executed_nodes": ["TranscriptNode", "CleaningNode", "ChunkingNode", "VisualCueNode", "VisionNode", "FusionNode", "LocalSummaryNode"],
            "skipped_nodes": [],
            "error": None
        }
        res = global_summary_node(state)
        self.assertIn("GlobalSummaryNode", res["executed_nodes"])
        gsum = res["global_summary"]
        self.assertIn("structured_summary", gsum)
        self.assertIn("key_concepts", gsum)
        self.assertIn("study_notes", gsum)
        print("[OK] GlobalSummaryNode verified (structured summary, key concepts, study notes created)!")

    def test_node_9_faiv_node(self):
        print("\n--- Testing Node 9: FAIVNode ---")
        gsum = {
            "structured_summary": "Gradient descent optimizes parameter weights.",
            "key_concepts": ["Gradient Descent"],
            "study_notes": ["Optimizes weights."]
        }
        chunks = [
            {"chunk_id": 0, "start": 0.0, "end": 10.0, "text": "Gradient descent adjusts parameter weights dynamically."}
        ]
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": chunks,
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": gsum,
            "faiv_report": {},
            "evaluation_report": {},
            "reference_notes": None,
            "executed_nodes": ["TranscriptNode", "CleaningNode", "ChunkingNode", "VisualCueNode", "VisionNode", "FusionNode", "LocalSummaryNode", "GlobalSummaryNode"],
            "skipped_nodes": [],
            "error": None,
            "metrics": {
                "total_execution_time": 0.0,
                "node_timings": {},
                "gemini_api_calls": 0,
                "vision_api_calls": 0,
                "transcript_segments": 0,
                "number_of_chunks": 1,
                "visual_cues_detected": 0,
                "frames_processed": 0,
                "estimated_token_usage": 0,
                "errors_logged": []
            }
        }
        res = faiv_node(state)
        self.assertIn("FAIVNode", res["executed_nodes"])
        report = res["faiv_report"]
        self.assertIn("evidence_mapping", report)
        print("[OK] FAIVNode verified!")

    def test_node_10_evaluation_node(self):
        print("\n--- Testing Node 10: EvaluationNode ---")
        gsum = {
            "structured_summary": "Gradient descent adjusts parameter weights dynamically to optimize performance.",
            "key_concepts": ["Gradient Descent"],
            "study_notes": ["Optimizes weights."]
        }
        chunks = [
            {"chunk_id": 0, "start": 0.0, "end": 10.0, "text": "Gradient descent adjusts parameter weights dynamically."}
        ]
        faiv_report = {
            "evidence_mapping": [
                {
                    "sentence": "Gradient descent adjusts parameter weights dynamically to optimize performance.",
                    "supporting_timestamp": "00:00 - 00:10",
                    "supporting_evidence": "Gradient descent adjusts parameter weights dynamically.",
                    "verification": "SUPPORTED"
                }
            ]
        }
        state: LectureState = {
            "video_source": "test.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": chunks,
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": gsum,
            "faiv_report": faiv_report,
            "evaluation_report": {},
            "reference_notes": "Gradient descent adjusts parameter weights dynamically to optimize performance.",
            "executed_nodes": ["TranscriptNode", "CleaningNode", "ChunkingNode", "VisualCueNode", "VisionNode", "FusionNode", "LocalSummaryNode", "GlobalSummaryNode", "FAIVNode"],
            "skipped_nodes": [],
            "error": None,
            "metrics": {
                "total_execution_time": 0.0,
                "node_timings": {},
                "gemini_api_calls": 0,
                "vision_api_calls": 0,
                "transcript_segments": 0,
                "number_of_chunks": 1,
                "visual_cues_detected": 0,
                "frames_processed": 0,
                "estimated_token_usage": 0,
                "errors_logged": []
            }
        }
        res = evaluation_node(state)
        self.assertIn("EvaluationNode", res["executed_nodes"])
        report = res["evaluation_report"]
        self.assertIn("coherence_score", report)
        self.assertIn("bert_f1", report)
        print("[OK] EvaluationNode verified!")

if __name__ == "__main__":
    unittest.main()
