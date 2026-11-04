import re
import json
from typing import Dict, Any, List
from utils.llm import get_llm

def run_geval_evaluation(
    summary: str, 
    notes: List[str], 
    transcript: str, 
    visual_info: str, 
    faiv_evidence: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Evaluates generated summary and study notes using G-Eval LLM-as-a-Judge.
    Compares summary + notes against source context (transcript, slides, FAIV logs).
    Returns scores out of 5 for Coherence, Completeness, Accuracy, Technical, Hallucination.
    """
    default_report = {
        "coherence_score": "0.0",
        "completeness_score": "0.0",
        "factual_accuracy_score": "0.0",
        "technical_accuracy_score": "0.0",
        "hallucination_score": "0.0",
        "overall_score": "0.0"
    }

    try:
        llm = get_llm()
    except Exception as e:
        print(f"[G-Eval Warning] LLM Provider not initialized: {e}")
        return default_report

    notes_str = "\n".join([f"- {n}" for n in notes])
    evidence_str = "\n".join([
        f"Statement: \"{item['sentence']}\" -> Verification: {item['verification']} (Evidence: \"{item['supporting_evidence'][:120]}\")"
        for item in faiv_evidence
    ])

    geval_prompt = (
        "You are an expert AI evaluator. Assess the quality of the generated educational materials below against the original lecture source.\n\n"
        "=== SOURCE CONTEXT ===\n"
        f"Clean Transcript:\n{transcript[:15000]}\n\n"
        f"Extracted Slide Details:\n{visual_info[:5000]}\n\n"
        f"FAIV Evidence Logs:\n{evidence_str[:5000]}\n\n"
        "=== GENERATED MATERIALS ===\n"
        f"Lecture Summary:\n{summary}\n\n"
        f"Study Notes:\n{notes_str}\n\n"
        "=== EVALUATION CRITERIA ===\n"
        "Rate the following aspects from 1.0 to 5.0 (where 1.0 is poor and 5.0 is perfect):\n"
        "1. Coherence: Is the summary logically structured, readable, and easy to understand?\n"
        "2. Completeness: Are all main lecture topics and essential concepts covered?\n"
        "3. Factual Accuracy: Do statements align correctly with facts mentioned in the original transcript?\n"
        "4. Technical Accuracy: Are equations, mathematical expressions, definitions, and slide concepts explained correctly?\n"
        "5. Hallucination Detection: Is the summary completely free of unsupported/out-of-scope information? (5.0 means no hallucinated information at all).\n\n"
        "Output ONLY a valid raw JSON block matching this schema:\n"
        "{\n"
        "  \"coherence_score\": \"<score>\",\n"
        "  \"completeness_score\": \"<score>\",\n"
        "  \"factual_accuracy_score\": \"<score>\",\n"
        "  \"technical_accuracy_score\": \"<score>\",\n"
        "  \"hallucination_score\": \"<score>\",\n"
        "  \"overall_score\": \"<average_score>\"\n"
        "}"
    )

    try:
        response = llm.invoke(geval_prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        
        # Robustly extract JSON block using braces matching
        json_str = content.strip()
        start_idx = json_str.find('{')
        end_idx = json_str.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = json_str[start_idx:end_idx + 1]
            
        parsed = json.loads(json_str)
        
        # Ensure all required keys exist and are formatted as strings
        report = {}
        for key in default_report.keys():
            val = parsed.get(key, "0.0")
            # Convert to float and round to 2 decimals to normalize
            try:
                report[key] = f"{float(val):.2f}"
            except ValueError:
                report[key] = "0.0"
        return report
    except Exception as ex:
        print(f"[G-Eval Error] Parsing or evaluation execution failed: {ex}")
        return default_report
