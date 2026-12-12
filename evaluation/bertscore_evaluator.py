import threading
from typing import Dict, Tuple, Any

_BERTSCORE_CACHE: Dict[str, Tuple[Any, Any]] = {}
_BERTSCORE_LOCK = threading.Lock()


def _get_bertscore_model(model_id: str):
    if model_id in _BERTSCORE_CACHE:
        return _BERTSCORE_CACHE[model_id]

    with _BERTSCORE_LOCK:
        if model_id in _BERTSCORE_CACHE:
            return _BERTSCORE_CACHE[model_id]
        import torch
        from transformers import AutoTokenizer, AutoModel

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            model = AutoModel.from_pretrained(model_id, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModel.from_pretrained(model_id)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        _BERTSCORE_CACHE[model_id] = (tokenizer, model)
        return tokenizer, model


def run_bertscore_evaluation(
    candidate: str, 
    reference: str, 
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> Dict[str, str]:
    """
    Computes a simplified token-level BERTScore using cached SentenceTransformers weights.
    Finds token-level contextual semantic similarities using cosine matches.
    Returns precision, recall, and f1 scores.
    """
    default_report = {
        "bert_precision": "0.0000",
        "bert_recall": "0.0000",
        "bert_f1": "0.0000"
    }

    if not candidate.strip() or not reference.strip():
        return default_report

    try:
        tokenizer, model = _get_bertscore_model(model_id)
    except Exception as e_remote:
        print(f"[BERTScore Warning] Failed to load transformer model: {e_remote}")
        return default_report

    try:
        import torch
        device = next(model.parameters()).device

        ref_inputs = tokenizer(reference, return_tensors="pt", truncation=True, max_length=512)
        cand_inputs = tokenizer(candidate, return_tensors="pt", truncation=True, max_length=512)

        ref_inputs = {k: v.to(device) for k, v in ref_inputs.items()}
        cand_inputs = {k: v.to(device) for k, v in cand_inputs.items()}

        with torch.no_grad():
            ref_outputs = model(**ref_inputs)
            cand_outputs = model(**cand_inputs)

        # Get last hidden states: [seq_len, hidden_dim]
        ref_emb = ref_outputs.last_hidden_state[0]
        cand_emb = cand_outputs.last_hidden_state[0]

        # Normalize
        ref_emb = ref_emb / (ref_emb.norm(dim=-1, keepdim=True) + 1e-8)
        cand_emb = cand_emb / (cand_emb.norm(dim=-1, keepdim=True) + 1e-8)

        # Cosine similarity matrix: [ref_len, cand_len]
        sim_matrix = torch.matmul(ref_emb, cand_emb.T)

        # Greedy matching
        recall = sim_matrix.max(dim=1).values.mean().item()
        precision = sim_matrix.max(dim=0).values.mean().item()
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

        return {
            "bert_precision": f"{max(0.0, min(1.0, precision)):.4f}",
            "bert_recall": f"{max(0.0, min(1.0, recall)):.4f}",
            "bert_f1": f"{max(0.0, min(1.0, f1)):.4f}"
        }
    except Exception as ex:
        print(f"[BERTScore Error] Embedding cosine calculation failed: {ex}")
        return default_report
