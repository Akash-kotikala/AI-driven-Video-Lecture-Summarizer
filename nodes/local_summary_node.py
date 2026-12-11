import time
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List
from state import LectureState, LocalSummary, FusedChunk
from utils.config import init_metrics, log_workflow_state
from utils.llm import get_llm, extract_text_content

BATCH_SIZE = 5

def process_batch_chunks_summary(batch: List[FusedChunk], llm, errors_logged: List[str]) -> Dict[int, LocalSummary]:
    results = {}
    if not llm:
        for fc in batch:
            cid = fc["chunk_id"]
            results[cid] = {
                "chunk_id": cid,
                "key_concepts": [f"Segment [{fc['start']}s - {fc['end']}s] Overview"],
                "important_explanation": f"Transcript segment ({fc['start']}s - {fc['end']}s): {fc['text'][:140]}...",
                "technical_definitions": []
            }
        return results

    prompt_chunks = []
    for fc in batch:
        cid = fc["chunk_id"]
        prompt_chunks.append(
            f"=== CHUNK ID {cid} (t={fc['start']}s to t={fc['end']}s) ===\n"
            f"Transcript Text: {fc['text']}\n"
            f"Visual Cue Description: {fc.get('visual_info') or 'None'}\n"
        )

    batch_prompt = (
        "You are an expert AI tutor. Transform the following raw transcript chunks into clean, structured, easy-to-understand lecture notes.\n\n"
        "For EACH Chunk ID listed below:\n"
        "1. Important Explanation: Write a 2-3 sentence clear explanation summarizing the core concept taught (Rephrase in simple, clear language. DO NOT copy-paste raw transcript sentences verbatim).\n"
        "2. Key Concepts: Extract 2-3 key concept terms/bullet points (e.g. '- Vector: Quantity with magnitude and direction').\n"
        "3. Technical Definitions: Include specific definitions or equations if present, otherwise write 'N/A'.\n\n"
        "STRICT FORMAT REQUIRED: Precede each summary block with '=== CHUNK ID <id> ==='\n\n"
        + "\n\n".join(prompt_chunks)
    )

    try:
        res = llm.invoke(batch_prompt)
        content = extract_text_content(res)
        blocks = re.split(r"(?:===|###)?\s*(?:CHUNK|Section)\s*(?:ID)?\s*(\d+)\s*(?:===|###|:|\n)?", content, flags=re.IGNORECASE)
        
        if len(blocks) > 1:
            for i in range(1, len(blocks), 2):
                cid = int(blocks[i].strip())
                b_text = blocks[i+1].strip()
                lines = [l.strip() for l in b_text.split("\n") if l.strip()]
                concepts = []
                for l in lines:
                    if l.startswith(("-", "*", "•")):
                        c_clean = re.sub(r"^(?:[-•]|\*(?!\*))\s*", "", l).replace("**", "").replace("`", "").strip()
                        c_clean = re.sub(r"^(Important Explanation|Key Concepts|Technical Definitions|Concepts):\s*", "", c_clean, flags=re.IGNORECASE)
                        if c_clean and c_clean.lower() not in ("n/a", "none"):
                            concepts.append(c_clean)
                concepts = concepts[:3]

                exp_lines = []
                for l in lines:
                    if l.startswith(("-", "*", "•")):
                        continue
                    if "CHUNK" in l.upper() or "====" in l:
                        continue
                    l_clean = l.replace("**", "").replace("`", "").strip()
                    l_clean = re.sub(r"^\d+\.\s*(Important Explanation|Key Concepts|Technical Definitions|Concepts):\s*", "", l_clean, flags=re.IGNORECASE)
                    l_clean = re.sub(r"^(Important Explanation|Key Concepts|Technical Definitions|Concepts):\s*", "", l_clean, flags=re.IGNORECASE)
                    if not l_clean or l_clean.lower() in ("key concepts", "technical definitions", "important explanation", "concepts", "n/a", "none"):
                        continue
                    exp_lines.append(l_clean)
                explanation = " ".join(exp_lines[:4]) if exp_lines else b_text[:300]

                definitions = []
                for l in lines:
                    if "definition" in l.lower() or ":" in l:
                        d_clean = re.sub(r"^(?:[-•]|\*(?!\*))\s*", "", l).replace("**", "").replace("`", "").strip()
                        d_clean = re.sub(r"^\d+\.\s*(Important Explanation|Key Concepts|Technical Definitions|Concepts):\s*", "", d_clean, flags=re.IGNORECASE)
                        d_clean = re.sub(r"^(Important Explanation|Key Concepts|Technical Definitions|Concepts):\s*", "", d_clean, flags=re.IGNORECASE)
                        if d_clean and d_clean.lower() not in ("n/a", "none", "key concepts", "technical definitions", "important explanation"):
                            definitions.append(d_clean)
                definitions = definitions[:2]

                results[cid] = {
                    "chunk_id": cid,
                    "key_concepts": concepts or [b_text[:40]],
                    "important_explanation": explanation,
                    "technical_definitions": [d for d in definitions if "N/A" not in d]
                }
    except Exception as ex:
        errors_logged.append(f"LLM LocalSummaryNode batch error: {ex}")
        raise ValueError(f"LLM LocalSummaryNode batch error: {ex}")

    # Fallback for any missing chunk
    for fc in batch:
        cid = fc["chunk_id"]
        if cid not in results:
            results[cid] = {
                "chunk_id": cid,
                "key_concepts": [f"Segment [{fc['start']}s - {fc['end']}s] Overview"],
                "important_explanation": f"Transcript segment ({fc['start']}s - {fc['end']}s): {fc['text'][:140]}...",
                "technical_definitions": []
            }

    return results

def local_summary_node(state: LectureState) -> Dict[str, Any]:
    t0 = time.time()
    metrics = init_metrics(state)

    fused = state.get("fused_chunks", [])
    executed = list(state.get("executed_nodes", []))
    executed.append("LocalSummaryNode")

    if not fused:
        err_msg = "Empty Chunks Error: LocalSummaryNode received empty fused chunks."
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    llm = get_llm()

    chunk_batches = [fused[i:i + BATCH_SIZE] for i in range(0, len(fused), BATCH_SIZE)]
    num_before_calls = len(fused)
    num_after_calls = len(chunk_batches) if llm else 0

    local_summary_map: Dict[int, LocalSummary] = {}
    api_calls_made = []

    if llm:
        api_calls_made.append(
            f"LLM API ({num_after_calls} batched API calls for {num_before_calls} total chunks)"
        )
        with ThreadPoolExecutor(max_workers=min(len(chunk_batches), 5)) as executor:
            future_map = {
                executor.submit(process_batch_chunks_summary, batch, llm, metrics["errors_logged"]): batch
                for batch in chunk_batches
            }
            for future in as_completed(future_map):
                try:
                    res_map = future.result()
                    local_summary_map.update(res_map)
                except Exception as ex:
                    raise ValueError(f"Local summary generation failed in thread pool: {ex}")

    for fc in fused:
        cid = fc["chunk_id"]
        if cid not in local_summary_map:
            sentences = [s.strip() for s in fc["text"].split(".") if len(s.strip()) > 10]
            local_summary_map[cid] = {
                "chunk_id": cid,
                "key_concepts": sentences[:2] if sentences else [fc["text"][:50]],
                "important_explanation": " ".join(sentences[:3]) if sentences else fc["text"],
                "technical_definitions": [f"Concept in segment [{fc['start']}s - {fc['end']}s]"]
            }

    local_summaries: List[LocalSummary] = [local_summary_map[fc["chunk_id"]] for fc in fused]

    if len(local_summaries) != len(fused):
        err_msg = f"LocalSummaryNode mismatch: Expected {len(fused)} summaries, got {len(local_summaries)}."
        state["error"] = err_msg
        metrics["errors_logged"].append(err_msg)
        raise ValueError(err_msg)

    duration = time.time() - t0

    metrics["gemini_api_calls"] += num_after_calls
    metrics["node_timings"]["LocalSummaryNode"] = round(duration, 4)
    batch_chars = sum(len(fc["text"]) for fc in fused)
    metrics["estimated_token_usage"] += (batch_chars // 4) + (num_after_calls * 300)

    reduction_pct = round(((num_before_calls - num_after_calls) / (num_before_calls or 1)) * 100, 1) if llm else 0.0

    print("\n" + "="*70)
    print(" NODE EXECUTION: LocalSummaryNode (OPTIMIZED BATCHING)")
    print("="*70)
    print(f" Input Received       : {len(fused)} fused chunks")
    print(f" API Calls BEFORE Opt : {num_before_calls} individual API calls")
    print(f" API Calls AFTER Opt  : {num_after_calls} batched API calls (Batch Size = {BATCH_SIZE})")
    print(f" API Reduction        : {reduction_pct}% reduction in total API calls!")
    print(f" Output Generated     : {len(local_summaries)} chunk summaries")
    print(f" Processing Time      : {duration:.4f} seconds")
    print("="*70)

    print("\n--- DEBUG: Local Summary Generation Verification ---")
    print(f"Total Chunk Count: {len(fused)}")
    for idx, fc in enumerate(fused):
        cid = fc["chunk_id"]
        chunk_text_len = len(fc["text"])
        ls = local_summary_map.get(cid, {})
        summary_text = ls.get("important_explanation", "")
        summary_len = len(summary_text)
        print(f"Chunk {idx + 1}/{len(fused)}:")
        print(f"  - Chunk ID      : {cid}")
        print(f"  - Chunk Length  : {chunk_text_len} characters")
        print(f"  - Summary Length: {summary_len} characters")
        print(f"  - Generated local summary: {summary_text[:120]}...")
    print("---------------------------------------------------\n")

    res_dict = {
        "local_summaries": local_summaries,
        "executed_nodes": executed,
        "metrics": metrics
    }
    log_workflow_state("LocalSummaryNode", state, res_dict)
    return res_dict
