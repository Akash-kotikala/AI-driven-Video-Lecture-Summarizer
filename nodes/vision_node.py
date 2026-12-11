import os
import time
import threading
import cv2
from typing import Dict, Any, List
from PIL import Image
from state import LectureState, VisualDescription
from utils.config import init_metrics, print_node_header, log_workflow_state

LOCAL_VISION_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
_LOCAL_VISION_MODEL = None
_LOCAL_VISION_PROCESSOR = None
_VISION_LOAD_LOCK = threading.Lock()
_VISION_INFER_LOCK = threading.Lock()

def get_local_hf_vision_model():
    global _LOCAL_VISION_MODEL, _LOCAL_VISION_PROCESSOR
    if _LOCAL_VISION_MODEL is not None and _LOCAL_VISION_PROCESSOR is not None:
        return _LOCAL_VISION_MODEL, _LOCAL_VISION_PROCESSOR

    with _VISION_LOAD_LOCK:
        if _LOCAL_VISION_MODEL is not None and _LOCAL_VISION_PROCESSOR is not None:
            return _LOCAL_VISION_MODEL, _LOCAL_VISION_PROCESSOR

        import torch
        from transformers import AutoProcessor

        print(f"\n[VisionNode] Lazy loading local Hugging Face vision model '{LOCAL_VISION_MODEL_ID}'...")

        try:
            _LOCAL_VISION_PROCESSOR = AutoProcessor.from_pretrained(LOCAL_VISION_MODEL_ID, trust_remote_code=True)
            
            has_cuda = torch.cuda.is_available()
            torch_dtype = torch.float16 if has_cuda else torch.float32
            device_map = "auto" if has_cuda else None

            try:
                from transformers import Qwen2_5_VLForConditionalGeneration
                _LOCAL_VISION_MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    LOCAL_VISION_MODEL_ID,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    trust_remote_code=True
                )
            except Exception:
                from transformers import AutoModelForVision2Seq
                _LOCAL_VISION_MODEL = AutoModelForVision2Seq.from_pretrained(
                    LOCAL_VISION_MODEL_ID,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    trust_remote_code=True
                )

            if not has_cuda and hasattr(_LOCAL_VISION_MODEL, "to"):
                _LOCAL_VISION_MODEL.to("cpu")

            print(f"[VisionNode] Local vision model '{LOCAL_VISION_MODEL_ID}' successfully loaded on {'CUDA (float16)' if has_cuda else 'CPU (float32)'}!")
            return _LOCAL_VISION_MODEL, _LOCAL_VISION_PROCESSOR

        except Exception as ex:
            print(f"[VisionNode Error] Failed to load local vision model '{LOCAL_VISION_MODEL_ID}': {ex}")
            return None, None

VISION_PROMPT = (
    "Analyze this educational lecture frame.\n"
    "Identify:\n"
    "- slide topic\n"
    "- diagrams\n"
    "- equations\n"
    "- charts\n"
    "- tables\n"
    "- important visual information.\n"
    "Only describe information visible in the image.\n"
    "Do not assume missing information."
)

def analyze_frame_with_hf_model(pil_img, timestamp: float, cue_text: str) -> str:
    model, processor = get_local_hf_vision_model()
    if not model or not processor:
        return f"Visual illustration corresponding to cue '{cue_text}' at t={timestamp}s."

    import torch
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": VISION_PROMPT}
                ]
            }
        ]
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text_prompt], images=[pil_img], padding=True, return_tensors="pt")

        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}

        with _VISION_INFER_LOCK, torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        return output_text.strip() if output_text and output_text.strip() else f"Visual slide at t={timestamp}s."

    except Exception as ex:
        print(f"[VisionNode Warning] Local HF vision inference error at t={timestamp}s: {ex}")
        return f"Visual description for cue '{cue_text}' at t={timestamp}s (Inference fallback)."

def vision_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)

    cues = state.get("visual_cues", [])
    video_source = state.get("video_source", "").strip().strip('"\'')
    executed = list(state.get("executed_nodes", []))
    executed.append("VisionNode")

    visual_descriptions: List[VisualDescription] = []

    if not cues:
        duration = time.time() - t0
        metrics["node_timings"]["VisionNode"] = round(duration, 4)
        print_node_header("VisionNode", "0 visual cues", "None", "0 visual descriptions generated", duration)
        res_dict = {
            "visual_descriptions": [],
            "executed_nodes": executed,
            "metrics": metrics
        }
        log_workflow_state("VisionNode", state, res_dict)
        return res_dict

    cap = None
    if os.path.exists(video_source):
        try:
            cap = cv2.VideoCapture(video_source)
        except Exception as ex:
            metrics["errors_logged"].append(f"OpenCV video file opening error: {ex}")

    for cue in cues:
        timestamp = cue["timestamp"]
        chunk_id = cue["chunk_id"]
        cue_text = cue["cue_text"]
        desc = f"Visual illustration corresponding to cue '{cue_text}' at t={timestamp}s."
        frame_captured = False

        if cap and cap.isOpened():
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                frame_no = int(timestamp * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
                ret, frame = cap.read()
                if ret and frame is not None:
                    frame_captured = True
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_frame)
                    desc = analyze_frame_with_hf_model(pil_img, timestamp, cue_text)
            except Exception as ex:
                err_msg = f"Local frame extraction / HF vision error at t={timestamp}s: {ex}"
                metrics["errors_logged"].append(err_msg)

        if not frame_captured:
            desc = f"Visual slide illustration corresponding to cue '{cue_text}' at t={timestamp}s."

        visual_descriptions.append({
            "timestamp": timestamp,
            "description": desc,
            "chunk_id": chunk_id
        })

    if cap:
        cap.release()

    duration = time.time() - t0

    metrics["frames_processed"] = len(visual_descriptions)
    metrics["node_timings"]["VisionNode"] = round(duration, 4)

    input_desc = f"{len(cues)} visual cues"
    api_desc = f"None (Local Hugging Face {LOCAL_VISION_MODEL_ID})"
    output_desc = f"{len(visual_descriptions)} visual frame descriptions generated"
    print_node_header("VisionNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "visual_descriptions": visual_descriptions,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("VisionNode", state, res_dict)
    return res_dict
