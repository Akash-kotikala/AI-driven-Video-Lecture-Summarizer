import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import create_app
from api_keys.loader import is_valid_api_key
from nodes.global_summary_node import global_summary_node
from nodes.local_summary_node import local_summary_node
from utils.export import format_summary_markdown, make_pdf_bytes
from utils.llm import extract_text_content
from utils.video import extract_youtube_id


class TestAPIKeysAndUtils(unittest.TestCase):
    def test_extract_text_content_from_multipart_blocks(self):
        class FakeMsg:
            def __init__(self, content):
                self.content = content

        msg = FakeMsg([
            {"type": "text", "text": "### Lecture Summary\n\nProcrastination is"},
            {"type": "text", "text": " rooted in discomfort avoidance.\n\n### Study Notes\n- Start small."},
        ])
        text = extract_text_content(msg)
        self.assertIn("### Lecture Summary", text)
        self.assertIn("Procrastination is rooted in discomfort avoidance.", text)

    def test_multipart_list_content_in_summary_nodes(self):
        class FakeMsg:
            def __init__(self, content):
                self.content = content

        class FakeLLM:
            def invoke(self, prompt):
                if "For EACH Chunk ID listed below:" in str(prompt):
                    return FakeMsg([
                        {"type": "text", "text": "=== CHUNK ID 0 ===\n1. **Important Explanation:** Starting small reduces friction.\n"},
                        {"type": "text", "text": "2. **Key Concepts:**\n- Five-Minute Rule: Commit for five minutes.\n3. **Technical Definitions:** N/A\n"},
                    ])
                return FakeMsg([
                    {"type": "text", "text": "### Lecture Summary\n\nStarting small overcomes"},
                    {"type": "text", "text": " resistance.\n\n### Study Notes\n- Use the five-minute rule.\n"},
                ])

        fake_llm = FakeLLM()
        with (
            patch("nodes.local_summary_node.get_llm", return_value=fake_llm),
            patch("nodes.global_summary_node.get_llm", return_value=fake_llm),
        ):
            state = {
                "video_source": "test.mp4",
                "chunks": [{"chunk_id": 0, "start": 0.0, "end": 30.0, "text": "Start for five minutes."}],
                "fused_chunks": [{"chunk_id": 0, "start": 0.0, "end": 30.0, "text": "Start for five minutes.", "visual_info": None}],
                "executed_nodes": [],
                "skipped_nodes": [],
                "metrics": {},
                "error": None,
            }
            local_res = local_summary_node(state)
            self.assertEqual(local_res["local_summaries"][0]["key_concepts"], ["Five-Minute Rule: Commit for five minutes."])
            state["local_summaries"] = local_res["local_summaries"]
            global_res = global_summary_node(state)
            gsum = global_res["global_summary"]
            self.assertEqual(gsum["structured_summary"], "Starting small overcomes resistance.")
            self.assertEqual(gsum["study_notes"], ["Use the five-minute rule."])
    def test_placeholder_keys_rejected(self):
        self.assertFalse(is_valid_api_key(""))
        self.assertFalse(is_valid_api_key("your_gemini_api_key_here"))
        self.assertFalse(is_valid_api_key("changeme"))
        self.assertTrue(is_valid_api_key("AIzaSyFakeValidKey12345"))

    def test_extract_youtube_id_ignores_local_paths(self):
        self.assertEqual(
            extract_youtube_id("https://www.youtube.com/watch?v=1j0X9QMF--M"),
            "1j0X9QMF--M",
        )
        self.assertEqual(
            extract_youtube_id("https://youtu.be/1j0X9QMF--M"),
            "1j0X9QMF--M",
        )
        self.assertEqual(
            extract_youtube_id("https://youtube.com/shorts/B6HUyyaPR8c"),
            "B6HUyyaPR8c",
        )
        self.assertIsNone(extract_youtube_id("/app/uploads/a1b2c3d4e5f_lecture.mp4"))
        self.assertIsNone(extract_youtube_id(r"D:\videos\lecture_01\video.mp4"))

    def test_export_helpers(self):
        md = format_summary_markdown(
            {
                "structured_summary": "Gradient descent minimizes loss.",
                "key_concepts": ["Gradient Descent"],
                "study_notes": ["Iteratively updates weights."],
            }
        )
        self.assertIn("# Lecture Summary", md)
        self.assertIn("Gradient descent minimizes loss.", md)
        pdf = make_pdf_bytes(md)
        self.assertTrue(pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", pdf)


class TestFastAPIDeployment(unittest.TestCase):
    def setUp(self):
        self.sample_result = {
            "video_source": "https://www.youtube.com/watch?v=1j0X9QMF--M",
            "global_summary": {
                "structured_summary": "Gradient descent optimizes neural networks.",
                "key_concepts": ["Gradient Descent", "Loss Function"],
                "study_notes": ["Adjusts weights to reduce error."],
            },
            "local_summaries": [
                {
                    "chunk_id": 0,
                    "key_concepts": ["Gradient Descent"],
                    "important_explanation": "Introduces gradient descent.",
                    "technical_definitions": [],
                }
            ],
            "faiv_report": {
                "total_statements": 1,
                "supported_statements": 1,
                "statements_needing_review": 0,
                "evidence_mapping": [],
                "status": "Completed",
            },
            "evaluation_report": {
                "coherence_score": "4.50",
                "completeness_score": "4.50",
                "factual_accuracy_score": "4.50",
                "technical_accuracy_score": "4.50",
                "hallucination_score": "5.00",
                "overall_score": "4.60",
                "bert_precision": "0.8500",
                "bert_recall": "0.8400",
                "bert_f1": "0.8450",
            },
            "executed_nodes": ["TranscriptNode", "GlobalSummaryNode"],
            "skipped_nodes": ["VisionNode"],
            "metrics": {"total_execution_time": 1.2},
        }

    def test_api_info_and_health(self):
        app = create_app()
        with TestClient(app) as client:
            res_info = client.get("/api/info")
            self.assertEqual(res_info.status_code, 200)
            self.assertEqual(res_info.json()["docs_url"], "/docs")

            res_health = client.get("/health")
            self.assertEqual(res_health.status_code, 200)
            body = res_health.json()
            self.assertEqual(body["status"], "ok")
            self.assertTrue(body["graph_ready"])
            self.assertIn("gemini", body["providers"])

    def test_summarize_requires_llm_key(self):
        env_patch = {
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "OPENAI_API_KEY": "",
            "HUGGINGFACE_API_KEY": "",
            "HF_TOKEN": "",
            "API_ACCESS_KEY": "",
        }
        with patch.dict(os.environ, env_patch, clear=False):
            with patch("api.app.has_any_llm_key", return_value=False):
                app = create_app()
                with TestClient(app) as client:
                    res = client.post(
                        "/api/v1/summarize",
                        json={"video_source": "https://www.youtube.com/watch?v=1j0X9QMF--M"},
                    )
                    self.assertEqual(res.status_code, 503)

    def test_summarize_and_api_access_key_auth(self):
        with (
            patch.dict(os.environ, {"API_ACCESS_KEY": "super-secret-token"}, clear=False),
            patch("api.app.has_any_llm_key", return_value=True),
            patch("api.app.run_summarization_pipeline", return_value=self.sample_result),
        ):
            app = create_app()
            with TestClient(app) as client:
                res_unauth = client.post(
                    "/api/v1/summarize",
                    json={"video_source": "https://www.youtube.com/watch?v=1j0X9QMF--M"},
                )
                self.assertEqual(res_unauth.status_code, 401)

                res_ok = client.post(
                    "/api/v1/summarize",
                    headers={"X-API-Key": "super-secret-token"},
                    json={"video_source": "https://www.youtube.com/watch?v=1j0X9QMF--M"},
                )
                self.assertEqual(res_ok.status_code, 200)
                self.assertEqual(
                    res_ok.json()["global_summary"]["structured_summary"],
                    "Gradient descent optimizes neural networks.",
                )

    def test_export_endpoints(self):
        with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
            app = create_app()
            with TestClient(app) as client:
                payload = {"global_summary": self.sample_result["global_summary"]}

                res_md = client.post("/api/v1/export/md", json=payload)
                self.assertEqual(res_md.status_code, 200)
                self.assertIn("Gradient descent optimizes neural networks.", res_md.text)

                res_txt = client.post("/api/v1/export/txt", json=payload)
                self.assertEqual(res_txt.status_code, 200)
                self.assertIn("Gradient descent optimizes neural networks.", res_txt.text)

                res_pdf = client.post("/api/v1/export/pdf", json=payload)
                self.assertEqual(res_pdf.status_code, 200)
                self.assertTrue(res_pdf.content.startswith(b"%PDF-1.4"))

    def test_upload_endpoint_validation_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_upload_dir = Path(tmpdir)
            with (
                patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False),
                patch("api.app.has_any_llm_key", return_value=True),
                patch("api.app.UPLOAD_DIR", tmp_upload_dir),
                patch("api.service.UPLOAD_DIR", tmp_upload_dir),
                patch("api.app.run_summarization_pipeline", return_value=self.sample_result),
            ):
                app = create_app()
                with TestClient(app) as client:
                    res_bad = client.post(
                        "/api/v1/summarize/upload",
                        files={"file": ("malware.exe", b"1234", "application/octet-stream")},
                    )
                    self.assertEqual(res_bad.status_code, 400)

                    res_ok = client.post(
                        "/api/v1/summarize/upload",
                        files={"file": ("lecture.mp4", b"fake-mp4-bytes", "video/mp4")},
                    )
                    self.assertEqual(res_ok.status_code, 200)
                    self.assertEqual(res_ok.json()["video_source"], "lecture.mp4")
                    self.assertEqual(list(tmp_upload_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
