from typing import Dict, Any


def _escape_pdf_text(text: str) -> str:
    # Normalize non-ASCII to latin-1 safe characters for standard Helvetica Type1 font
    safe = text.encode("latin-1", "replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf_bytes(text: str) -> bytes:
    """Generates a standard PDF byte stream in pure Python."""
    lines = _escape_pdf_text(text or "").split("\n")
    stream_lines = ["BT", "/F1 11 Tf", "50 790 Td", "14 TL"]
    for line in lines:
        if not line:
            stream_lines.append("() Tj T*")
            continue
        chunks = [line[i : i + 85] for i in range(0, len(line), 85)]
        for chunk in chunks:
            stream_lines.append(f"({chunk}) Tj T*")
    stream_lines.append("ET")
    stream_content = "\n".join(stream_lines) + "\n"
    stream_bytes = stream_content.encode("latin-1", "ignore")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"endstream\nendobj\n",
    ]

    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objs:
        offsets.append(len(body))
        body.extend(obj)

    xref_offset = len(body)
    xref = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")

    body.extend(b"".join(xref))
    body.extend(trailer)
    return bytes(body)


def format_summary_markdown(global_summary: Dict[str, Any]) -> str:
    """Formats structured summary, key concepts, and study notes as clean Markdown."""
    structured = (global_summary or {}).get("structured_summary", "") or "*No summary generated.*"
    key_concepts = (global_summary or {}).get("key_concepts", []) or []
    study_notes = (global_summary or {}).get("study_notes", []) or []

    sections = ["# Lecture Summary", "", structured]
    if key_concepts:
        sections.extend(["", "## Key Concepts", ""])
        sections.extend([f"- {c}" for c in key_concepts])
    if study_notes:
        sections.extend(["", "## Study Notes", ""])
        sections.extend([f"- {n}" for n in study_notes])
    return "\n".join(sections).strip() + "\n"
