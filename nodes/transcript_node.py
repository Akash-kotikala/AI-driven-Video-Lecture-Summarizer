import os
import glob
import time
from typing import Dict, Any, List
from state import LectureState, TranscriptSegment
from utils.config import init_metrics, print_node_header, log_workflow_state
from utils.video import extract_youtube_id
from utils.transcript import (
    fetch_youtube_transcript_api,
    transcribe_youtube_audio,
    transcribe_youtube_with_gemini,
    transcribe_local_file,
)
from api_keys.loader import get_gemini_api_key

def transcript_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)
    executed = list(state.get("executed_nodes", []))
    executed.append("TranscriptNode")

    source = state.get("video_source", "").strip().strip('"\'')
    state["video_source"] = source
    if not source:
        err_msg = "Invalid Input: Video source URL or local file path is empty."
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    raw_transcript: List[TranscriptSegment] = []
    api_calls_made = []

    # Check if input is a URL or YouTube ID
    is_url = source.startswith(("http://", "https://", "www.")) or (len(source) == 11 and not os.path.isabs(source))

    if not is_url:
        if os.path.isdir(source):
            video_files = []
            for ext in ("*.mp4", "*.mkv", "*.avi", "*.mov", "*.mp3", "*.wav", "*.m4a"):
                video_files.extend(glob.glob(os.path.join(source, ext)))
                video_files.extend(glob.glob(os.path.join(source, "**", ext), recursive=True))
            if video_files:
                source = video_files[0]
                state["video_source"] = source
            else:
                err_msg = f"Directory Error: '{source}' is a directory with no supported files. Please specify a direct file path or a YouTube URL."
                state["error"] = err_msg
                metrics["errors_logged"].append(err_msg)
                raise ValueError(err_msg)
        elif not os.path.exists(source):
            err_msg = f"File Not Found: The specified local file or directory '{source}' does not exist on disk."
            state["error"] = err_msg
            metrics["errors_logged"].append(err_msg)
            raise ValueError(err_msg)

    yt_id = extract_youtube_id(source)
    if yt_id:
        try:
            api_calls_made.append(f"YouTubeTranscriptApi list/fetch('{yt_id}')")
            raw_transcript = fetch_youtube_transcript_api(yt_id)
        except Exception as e:
            warn_msg = f"YouTubeTranscriptApi caption fetch unavailable for ID '{yt_id}': {e}"
            api_calls_made.append(warn_msg)
            metrics["errors_logged"].append(warn_msg)

        # Fallback: Download audio via yt-dlp & transcribe with whisper
        if not raw_transcript:
            try:
                api_calls_made.append("yt-dlp audio download + faster-whisper STT")
                raw_transcript = transcribe_youtube_audio(yt_id)
            except Exception as ex:
                err_msg = f"yt-dlp audio extraction / whisper STT fallback error: {ex}"
                api_calls_made.append(err_msg)
                metrics["errors_logged"].append(err_msg)
        # Fallback 2: Gemini native YouTube URL understanding (works when YouTube blocks cloud IPs)
        if not raw_transcript:
            gemini_key = get_gemini_api_key()
            if gemini_key:
                try:
                    api_calls_made.append("Gemini YouTube URL fallback")
                    raw_transcript = transcribe_youtube_with_gemini(yt_id, gemini_key)
                except Exception as ex_g:
                    err_msg = f"Gemini YouTube fallback error: {ex_g}"
                    api_calls_made.append(err_msg)
                    metrics["errors_logged"].append(err_msg)
    elif os.path.exists(source):
        try:
            api_calls_made.append("faster-whisper local file transcription")
            raw_transcript = transcribe_local_file(source)
        except Exception as ex:
            err_msg = f"faster-whisper local video transcription error: {ex}"
            api_calls_made.append(err_msg)
            metrics["errors_logged"].append(err_msg)

    if not raw_transcript:
        detail = metrics["errors_logged"][-1] if metrics["errors_logged"] else "No transcript returned."
        err_msg = (
            f"Transcript Failure for '{source}': {detail} "
            "Tip: YouTube often blocks cloud server IPs—set YOUTUBE_PROXY_URL / YOUTUBE_COOKIES_TXT in Render env, or use Upload File."
        )
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    duration = time.time() - t0
    
    metrics["transcript_segments"] = len(raw_transcript)
    metrics["node_timings"]["TranscriptNode"] = round(duration, 4)
    char_count = sum(len(seg["text"]) for seg in raw_transcript)
    metrics["estimated_token_usage"] += (char_count // 4)

    input_desc = f"Video Source: '{source}'"
    api_desc = ", ".join(api_calls_made) if api_calls_made else "None (direct state)"
    output_desc = f"{len(raw_transcript)} timestamped raw transcript segments"
    print_node_header("TranscriptNode", input_desc, api_desc, output_desc, duration)

    res_dict = {
        "raw_transcript": raw_transcript,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("TranscriptNode", state, res_dict)
    return res_dict
