import time
import re
from typing import Dict, Any, List
from state import LectureState, GlobalSummary
from utils.config import init_metrics, print_node_header, log_workflow_state
from utils.llm import get_llm, extract_text_content

def clean_global_summary(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(
        r"^(?:Here is the summary of the lecture|Here is a structured summary of the video lecture|Here is the global lecture summary|Summary|Structured Summary):\s*\n*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith('`') and cleaned.endswith('`')):
        cleaned = cleaned[1:-1].strip()
    return cleaned

def global_summary_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)

    local_sums = state.get("local_summaries", [])
    executed = list(state.get("executed_nodes", []))
    executed.append("GlobalSummaryNode")

    if not local_sums:
        err_msg = "Empty Local Summaries Error: GlobalSummaryNode received empty local summaries."
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    # Determine lecture length
    chunks = state.get("chunks", [])
    total_duration = 0.0
    if chunks:
        total_duration = chunks[-1]["end"] - chunks[0]["start"]

    is_short = total_duration < 300.0 # 5 minutes threshold
    length_directive = (
        "This is a SHORT lecture. Write a concise, 1-paragraph summary of the main points."
        if is_short else
        "This is a LONG lecture. Write a detailed, comprehensive summary of multiple paragraphs."
    )

    llm = get_llm()
    api_calls_made = []
    
    combined_concepts = []
    combined_explanations = []
    combined_definitions = []

    lecture_sections = []
    for ls in local_sums:
        combined_concepts.extend(ls.get("key_concepts", []))
        exp_text = ls.get("important_explanation", "").strip()
        exp_text = re.sub(r"^Transcript segment \([^)]+\):\s*", "", exp_text)
        lecture_sections.append(f"Section {ls['chunk_id'] + 1}: {exp_text}")
        combined_definitions.extend(ls.get("technical_definitions", []))

    lecture_text_block = "\n\n".join(lecture_sections)

    if llm:
        try:
            api_calls_made.append("LLM API (Global synthesis)")
            prompt = (
                "You are an expert AI tutor. Analyze the lecture sections below and synthesize them into high-quality, structured study notes.\n\n"
                f"Lecture Content Sections:\n{lecture_text_block}\n\n"
                f"DIRECTIVE: {length_directive}\n\n"
                "REQUIRED STRUCTURE:\n\n"
                "### Lecture Summary\n"
                "[Provide the summary here based on the direct length instructions above.]\n\n"
                "### Study Notes\n"
                "[Provide bullet points of concise, clear study notes here. Do NOT include flashcards, quizzes, MCQs, or FAQs. Keep it purely informative.]\n\n"
                "CRITICAL RULES:\n"
                "- Synthesize directly from the provided Lecture Content Sections.\n"
                "- Do NOT output meta responses like 'Please paste the lecture text'.\n"
                "- Do NOT output template placeholders. Write complete, informative sentences."
            )
            res = llm.invoke(prompt)
            text_resp = extract_text_content(res)
            text_resp = re.sub(r"^(?:User Safety:\s*\w+|Safety Rating:[^\n]+|Status:\s*\w+)\s*", "", text_resp, flags=re.IGNORECASE).strip()

            # Parse executive summary and study notes from response
            summary_part = ""
            notes_part = []
            
            # Extract summary
            sum_match = re.search(r"###?\s*Lecture Summary[:\n]+(.*?)(?=\n###|\n\n#|$)", text_resp, re.DOTALL | re.IGNORECASE)
            if sum_match:
                summary_part = sum_match.group(1).strip()
            else:
                notes_split = re.split(r"\n###?\s*Study Notes[:\n]+", text_resp, maxsplit=1, flags=re.IGNORECASE)
                summary_part = notes_split[0].strip()

            # Extract study notes
            notes_match = re.search(r"###?\s*Study Notes[:\n]+(.*?)(?=\n###|\n\n#|$)", text_resp, re.DOTALL | re.IGNORECASE)
            if notes_match:
                notes_text = notes_match.group(1).strip()
                notes_part = [
                    re.sub(r"^(?:[-•]|\*(?!\*))\s*", "", n.strip())
                    for n in notes_text.split("\n")
                    if n.strip()
                ]
            else:
                notes_part = [d for d in combined_definitions if "N/A" not in d]

            global_summary: GlobalSummary = {
                "structured_summary": clean_global_summary(summary_part),
                "key_concepts": list(dict.fromkeys([c for c in combined_concepts if not c.startswith("Segment")])),
                "study_notes": notes_part
            }
            duration = time.time() - t0

            metrics["gemini_api_calls"] += 1
            metrics["node_timings"]["GlobalSummaryNode"] = round(duration, 4)
            metrics["estimated_token_usage"] += (len(text_resp) // 4) + 400

            input_desc = f"{len(local_sums)} local summaries"
            api_desc = ", ".join(api_calls_made)
            output_desc = "Final Structured Lecture Summary and Study Notes"
            print_node_header("GlobalSummaryNode", input_desc, api_desc, output_desc, duration)

            res_dict = {
                "global_summary": global_summary,
                "executed_nodes": executed,
                "metrics": metrics
            }
            log_workflow_state("GlobalSummaryNode", state, res_dict)
            return res_dict
        except Exception as ex:
            raise ValueError(f"Global summary generation failed due to LLM error: {ex}")

    raise ValueError("LLM client not configured. Unable to run GlobalSummaryNode.")
