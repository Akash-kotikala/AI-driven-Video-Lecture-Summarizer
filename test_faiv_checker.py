import unittest
from state import LectureState
from nodes.faiv_node import extract_summary_statements, format_seconds_to_mmss, faiv_node

class TestFAIVChecker(unittest.TestCase):

    def setUp(self):
        self.mock_chunks = [
            {
                "chunk_id": 0,
                "start": 5.0,
                "end": 20.0,
                "text": "Vectors are mathematical quantities that possess both magnitude and direction."
            },
            {
                "chunk_id": 1,
                "start": 20.0,
                "end": 45.0,
                "text": "Scalars only have magnitude. Common examples include temperature, mass, and time."
            }
        ]

        self.mock_state: LectureState = {
            "video_source": "test_lecture.mp4",
            "raw_transcript": [],
            "cleaned_transcript": [],
            "chunks": self.mock_chunks,
            "visual_cues": [],
            "visual_descriptions": [],
            "fused_chunks": [],
            "local_summaries": [],
            "global_summary": {
                "structured_summary": (
                    "### Executive Summary\n"
                    "Vectors are mathematical quantities combining magnitude and direction.\n"
                    "Scalars represent physical measurements with magnitude only.\n"
                    "Intergalactic starships travel faster than light using warp drives."
                ),
                "key_concepts": ["Vector", "Scalar"],
                "study_notes": []
            },
            "faiv_report": {},
            "executed_nodes": [],
            "skipped_nodes": [],
            "metrics": {
                "total_execution_time": 0.0,
                "node_timings": {},
                "gemini_api_calls": 0,
                "vision_api_calls": 0,
                "transcript_segments": 0,
                "number_of_chunks": 2,
                "visual_cues_detected": 0,
                "frames_processed": 0,
                "estimated_token_usage": 0,
                "errors_logged": []
            },
            "error": None
        }

    def test_timestamp_formatting(self):
        self.assertEqual(format_seconds_to_mmss(5.0), "00:05")
        self.assertEqual(format_seconds_to_mmss(125.0), "02:05")

    def test_statement_extraction(self):
        summary = "### Overview\n- Vectors have magnitude and direction. Scalars only have magnitude."
        stmts = extract_summary_statements(summary)
        self.assertEqual(len(stmts), 2)
        self.assertIn("Vectors have magnitude and direction.", stmts)

    def test_faiv_checking(self):
        res = faiv_node(self.mock_state)
        report = res["faiv_report"]
        
        self.assertIn("total_statements", report)
        self.assertIn("supported_statements", report)
        self.assertIn("statements_needing_review", report)
        self.assertIn("evidence_mapping", report)

        mapping = report["evidence_mapping"]
        self.assertEqual(len(mapping), 3)

        # First statement should be SUPPORTED
        self.assertEqual(mapping[0]["verification"], "SUPPORTED")
        self.assertIn("00:05", mapping[0]["supporting_timestamp"])

        # Third statement should be NEEDS REVIEW
        self.assertEqual(mapping[2]["verification"], "NEEDS REVIEW")

if __name__ == "__main__":
    unittest.main()
