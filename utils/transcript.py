import os
import glob
import tempfile
import threading
from typing import List, Dict, Any

_WHISPER_MODEL = None
_WHISPER_LOCK = threading.Lock()


def get_whisper_model():
    global _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is None:
            from faster_whisper import WhisperModel
            model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny")
            device = os.getenv("WHISPER_DEVICE", "cpu")
            compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
            _WHISPER_MODEL = WhisperModel(model_size, device=device, compute_type=compute_type)
        return _WHISPER_MODEL

def fetch_youtube_transcript_api(yt_id: str) -> List[Dict[str, Any]]:
    from youtube_transcript_api import YouTubeTranscriptApi
    api = YouTubeTranscriptApi()
    
    transcript_list = api.list(yt_id)
    
    try:
        transcript = transcript_list.find_transcript(['en'])
    except Exception:
        try:
            transcript = transcript_list.find_manually_created_transcript([])
        except Exception:
            try:
                transcript = next(iter(transcript_list))
            except Exception as e_iter:
                raise ValueError(f"No transcripts available in the transcript list: {e_iter}")
    
    api_transcript = transcript.fetch()
    raw_transcript = []
    
    for item in api_transcript:
        text_val = getattr(item, 'text', None) if hasattr(item, 'text') else item.get('text', '')
        start_val = getattr(item, 'start', None) if hasattr(item, 'start') else item.get('start', 0.0)
        dur_val = getattr(item, 'duration', None) if hasattr(item, 'duration') else item.get('duration', 0.0)

        start = round(float(start_val), 2)
        end = round(start + float(dur_val), 2)
        text = str(text_val).replace("\n", " ").strip()
        if text:
            raw_transcript.append({"start": start, "end": end, "text": text})
            
    return raw_transcript

def transcribe_youtube_audio(yt_id: str) -> List[Dict[str, Any]]:
    import yt_dlp

    raw_transcript = []
    with tempfile.TemporaryDirectory() as tmpdir:
        out_prefix = os.path.join(tmpdir, "audio")
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': out_prefix + '.%(ext)s',
            'quiet': True
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={yt_id}"])
        
        downloaded_files = glob.glob(out_prefix + ".*")
        if downloaded_files:
            audio_file = downloaded_files[0]
            model = get_whisper_model()
            segments, _ = model.transcribe(audio_file)
            for s in segments:
                raw_transcript.append({
                    "start": round(float(s.start), 2),
                    "end": round(float(s.end), 2),
                    "text": s.text.strip()
                })
    return raw_transcript

def transcribe_local_file(source: str) -> List[Dict[str, Any]]:
    raw_transcript = []
    model = get_whisper_model()
    segments, _ = model.transcribe(source)
    for s in segments:
        raw_transcript.append({
            "start": round(float(s.start), 2),
            "end": round(float(s.end), 2),
            "text": s.text.strip()
        })
    return raw_transcript
