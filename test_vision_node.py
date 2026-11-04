import time
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from state import LectureState
from nodes.vision_node import vision_node, LOCAL_VISION_MODEL_ID

def create_sample_slide_image(file_path: str, title: str, content: str):
    """
    Generates a synthetic lecture slide image with text, diagrams, and equations for testing.
    """
    img = Image.new("RGB", (800, 600), color=(245, 247, 250))
    draw = ImageDraw.Draw(img)

    # Header banner
    draw.rectangle([0, 0, 800, 80], fill=(30, 60, 114))
    draw.text((30, 25), title, fill=(255, 255, 255))

    # Content text
    draw.text((40, 120), content, fill=(30, 30, 30))

    # Draw diagram box / chart representation
    draw.rectangle([400, 180, 750, 520], outline=(0, 102, 204), width=3)
    draw.text((420, 200), "[ Diagram / Chart Area ]", fill=(0, 102, 204))
    draw.line([(450, 480), (700, 480)], fill=(50, 50, 50), width=2) # X Axis
    draw.line([(450, 480), (450, 250)], fill=(50, 50, 50), width=2) # Y Axis
    draw.line([(450, 480), (550, 350), (650, 300), (700, 260)], fill=(220, 50, 50), width=3) # Curve

    img.save(file_path)

def test_standalone_vision_node():
    print("Preparing test images for VisionNode independent verification...")
    os.makedirs("scratch", exist_ok=True)
    slide1_path = os.path.join("scratch", "test_slide_1.png")
    slide2_path = os.path.join("scratch", "test_slide_2.png")

    create_sample_slide_image(
        slide1_path,
        "Lecture 5: Vector Calculus & Directional Forces",
        "Key Concept: Vector Field F(x, y) = -y i + x j\nEquation: div(F) = 0, curl(F) = 2\nObserve the directional vector arrows in the plot."
    )

    create_sample_slide_image(
        slide2_path,
        "Lecture 8: Neural Network Architecture Diagram",
        "Architecture: Input Layer -> Hidden Layers (ReLU) -> Output Layer (Softmax)\nChart: Loss Function Curve J(W, b) over 100 Epochs."
    )

    # Mock video file from test images
    mock_video_path = os.path.join("scratch", "mock_lecture_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(mock_video_path, fourcc, 1.0, (800, 600))
    img1_cv = cv2.imread(slide1_path)
    img2_cv = cv2.imread(slide2_path)
    
    # Frame 0 (t=0s), Frame 1 (t=1s), Frame 2 (t=2s)
    out.write(img1_cv)
    out.write(img1_cv)
    out.write(img2_cv)
    out.write(img2_cv)
    out.release()

    # Input state with 2 visual cues (t=1.0s and t=3.0s)
    test_state: LectureState = {
        "video_source": mock_video_path,
        "raw_transcript": [],
        "cleaned_transcript": [],
        "chunks": [],
        "visual_cues": [
            {"timestamp": 1.0, "cue_text": "look at this vector graph", "chunk_id": 0},
            {"timestamp": 3.0, "cue_text": "observe the architecture diagram", "chunk_id": 1}
        ],
        "visual_descriptions": [],
        "fused_chunks": [],
        "local_summaries": [],
        "global_summary": {},
        "executed_nodes": [],
        "skipped_nodes": [],
        "metrics": {
            "total_execution_time": 0.0,
            "node_timings": {},
            "gemini_api_calls": 0,
            "vision_api_calls": 0,
            "transcript_segments": 0,
            "number_of_chunks": 2,
            "visual_cues_detected": 2,
            "frames_processed": 0,
            "estimated_token_usage": 0,
            "errors_logged": []
        },
        "error": None
    }

    t0 = time.time()
    result = vision_node(test_state)
    inference_time = round(time.time() - t0, 4)

    descriptions = result.get("visual_descriptions", [])

    print("\n" + "="*45)
    print("VISION NODE TEST REPORT")
    print("="*45)
    print(f"Model: {LOCAL_VISION_MODEL_ID}")
    print(f"Input frames: {len(test_state['visual_cues'])}")
    print(f"Frames processed: {len(descriptions)}")
    print(f"Inference time: {inference_time}s")
    print("Generated descriptions:")
    for idx, d in enumerate(descriptions, 1):
        print(f"  [{idx}] (t={d['timestamp']}s): {d['description']}")
    print("="*45 + "\n")

if __name__ == "__main__":
    test_standalone_vision_node()
