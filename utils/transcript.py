import os
import re
import glob
import json
import tempfile
import threading
from typing import List, Dict, Any

import requests

_WHISPER_MODEL = None
_WHISPER_LOCK = threading.Lock()
_EN_LANGS = ["en", "en-US", "en-GB", "en-IN", "en-AU"]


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

    proxy_url = (os.getenv("YOUTUBE_PROXY_URL") or "").strip()
    if proxy_url:
        from youtube_transcript_api.proxies import GenericProxyConfig
        api = YouTubeTranscriptApi(proxy_config=GenericProxyConfig(http_url=proxy_url, https_url=proxy_url))
    else:
        api = YouTubeTranscriptApi()

    transcript_list = api.list(yt_id)

    try:
        transcript = transcript_list.find_transcript(_EN_LANGS)
    except Exception:
        try:
            transcript = transcript_list.find_generated_transcript(_EN_LANGS)
        except Exception:
            try:
                transcript = next(iter(transcript_list))
            except Exception as e_iter:
                raise ValueError(f"No transcripts available: {e_iter}")

    api_transcript = transcript.fetch()
    raw_transcript = []

    for item in api_transcript:
        text_val = getattr(item, "text", None) if hasattr(item, "text") else item.get("text", "")
        start_val = getattr(item, "start", None) if hasattr(item, "start") else item.get("start", 0.0)
        dur_val = getattr(item, "duration", None) if hasattr(item, "duration") else item.get("duration", 0.0)

        start = round(float(start_val), 2)
        end = round(start + float(dur_val), 2)
        text = str(text_val).replace("\n", " ").strip()
        if text:
            raw_transcript.append({"start": start, "end": end, "text": text})

    return raw_transcript


def transcribe_youtube_audio(yt_id: str) -> List[Dict[str, Any]]:
    import yt_dlp

    raw_transcript = []
    proxy_url = (os.getenv("YOUTUBE_PROXY_URL") or "").strip()
    cookies_txt = (os.getenv("YOUTUBE_COOKIES_TXT") or "").strip()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_prefix = os.path.join(tmpdir, "audio")
        ydl_opts: Dict[str, Any] = {
            "format": "bestaudio/best",
            "outtmpl": out_prefix + ".%(ext)s",
            "quiet": True,
            "no_warnings": True,
        }
        if proxy_url:
            ydl_opts["proxy"] = proxy_url
        if cookies_txt:
            cookie_file = os.path.join(tmpdir, "cookies.txt")
            with open(cookie_file, "w", encoding="utf-8") as cf:
                cf.write(cookies_txt)
            ydl_opts["cookiefile"] = cookie_file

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
                    "text": s.text.strip(),
                })
    return raw_transcript


def transcribe_youtube_with_gemini(yt_id: str, api_key: str) -> List[Dict[str, Any]]:
    """Fallback for cloud IPs blocked by YouTube: asks Gemini to transcribe concisely."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key.strip()}"
    payload = {
        "contents": [{
            "parts": [
                {"file_data": {"file_uri": f"https://www.youtube.com/watch?v={yt_id}"}},
                {"text": 'Return ONLY a compact JSON array of key spoken segments: [{"start":0,"end":30,"text":"..."}]. Keep text concise.'}
            ]
        }],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024},
    }
    resp = requests.post(url, json=payload, timeout=60)
    if resp.status_code != 200:
        raise ValueError(f"Gemini video fallback HTTP {resp.status_code}: {resp.text[:200]}")
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    match = re.search(r"\[[\s\S]*\]", text)
    items = json.loads(match.group(0) if match else text)
    return [
        {"start": float(i.get("start", 0)), "end": float(i.get("end", 0)), "text": str(i.get("text", "")).strip()}
        for i in items
        if str(i.get("text", "")).strip()
    ]


def transcribe_local_file(source: str) -> List[Dict[str, Any]]:
    raw_transcript = []
    model = get_whisper_model()
    segments, _ = model.transcribe(source)
    for s in segments:
        raw_transcript.append({
            "start": round(float(s.start), 2),
            "end": round(float(s.end), 2),
            "text": s.text.strip(),
        })
    return raw_transcript
