import os
import glob
import tempfile
from typing import List, Dict, Any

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
    from faster_whisper import WhisperModel
    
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
            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segments, _ = model.transcribe(audio_file)
            for s in segments:
                raw_transcript.append({
                    "start": round(float(s.start), 2),
                    "end": round(float(s.end), 2),
                    "text": s.text.strip()
                })
    return raw_transcript

def transcribe_local_file(source: str) -> List[Dict[str, Any]]:
    from faster_whisper import WhisperModel
    raw_transcript = []
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(source)
    for s in segments:
        raw_transcript.append({
            "start": round(float(s.start), 2),
            "end": round(float(s.end), 2),
            "text": s.text.strip()
        })
    return raw_transcript
