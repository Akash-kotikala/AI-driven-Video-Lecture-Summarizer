import os
import re
from typing import Optional

def extract_youtube_id(url_or_id: str) -> Optional[str]:
    if not url_or_id:
        return None
    url_or_id = url_or_id.strip()
    if os.path.exists(url_or_id):
        return None
    lower = url_or_id.lower()
    if "youtube.com" in lower or "youtu.be" in lower:
        pattern = r"(?:v=|\/shorts\/|\/embed\/|\/v\/|youtu\.be\/)([a-zA-Z0-9_-]{11})"
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", url_or_id):
        return url_or_id
    return None
