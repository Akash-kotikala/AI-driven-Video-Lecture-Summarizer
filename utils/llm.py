import os
import requests
from typing import Any
from api_keys.loader import (
    load_api_keys,
    get_gemini_api_key,
    get_openrouter_api_key,
    get_huggingface_api_key,
    has_any_llm_key,
)

def call_openrouter(prompt: str, api_key: str, model: str = None) -> str:
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "http://localhost:8000"),
        "X-Title": "AI Lecture Summarizer",
        "Content-Type": "application/json"
    }
    
    models_to_try = []
    if model:
        models_to_try.append(model)
        
    # Sequence of fallback models including free and highly active models
    models_to_try.extend([
        "google/gemma-4-31b-it:free",
        "deepseek/deepseek-chat",
        "meta-llama/llama-3.3-70b-instruct",
        "poolside/laguna-s-2.1:free"
    ])
    
    errors = []
    for m in models_to_try:
        payload = {
            "model": m,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2
        }
        try:
            resp = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=45)
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            else:
                errors.append(f"{m} failed (HTTP {resp.status_code}): {resp.text.strip()}")
        except Exception as e:
            errors.append(f"{m} exception: {e}")
            
    raise ValueError("OpenRouter API Error (all models failed): " + " | ".join(errors))

def call_huggingface(prompt: str, api_key: str, model: str = "meta-llama/Llama-3.2-3B-Instruct") -> str:
    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    api_url = f"https://api-inference.huggingface.co/models/{model}"
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 1024, "temperature": 0.2, "return_full_text": False}
    }
    resp = requests.post(api_url, headers=headers, json=payload, timeout=45)
    if resp.status_code == 200:
        data = resp.json()
        if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
            return data[0]["generated_text"]
        elif isinstance(data, dict) and "generated_text" in data:
            return data["generated_text"]
        return str(data)
    else:
        raise ValueError(f"HuggingFace API Error {resp.status_code}: {resp.text}")

def call_gemini_rest(prompt: str, api_key: str, model: str = "gemini-1.5-flash") -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key.strip()}"
    headers = {
        "Content-Type": "application/json"
    }
    payload = {
        "contents": [{
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "temperature": 0.2
        }
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=45)
    if resp.status_code == 200:
        data = resp.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            raise ValueError(f"Unexpected Gemini API response structure: {data}")
    else:
        raise ValueError(f"Gemini API REST Error {resp.status_code}: {resp.text}")

class LLMResponse:
    def __init__(self, content: str):
        self.content = content


def extract_text_content(response_or_content: Any) -> str:
    """Normalize LangChain AIMessage / Gemini multi-part block lists into plain text."""
    raw = response_or_content.content if hasattr(response_or_content, "content") else response_or_content
    if isinstance(raw, list):
        chunks = []
        for item in raw:
            if isinstance(item, dict):
                if "text" in item and item["text"] is not None:
                    chunks.append(str(item["text"]))
                elif item.get("type") == "text":
                    chunks.append(str(item.get("content", "")))
            elif hasattr(item, "text") and item.text is not None:
                chunks.append(str(item.text))
            elif isinstance(item, str):
                chunks.append(item)
            else:
                chunks.append(str(item))
        return "".join(chunks)
    if raw is None:
        return ""
    return str(raw)

class UnifiedLLM:
    def invoke(self, prompt_input: Any) -> Any:
        load_api_keys()

        if isinstance(prompt_input, list):
            parts = []
            for m in prompt_input:
                if hasattr(m, 'content'):
                    if isinstance(m.content, list):
                        for c in m.content:
                            if isinstance(c, dict) and c.get('type') == 'text':
                                parts.append(c.get('text', ''))
                    else:
                        parts.append(str(m.content))
                else:
                    parts.append(str(m))
            prompt_str = "\n".join(parts)
        else:
            prompt_str = str(prompt_input)

        errors = []

        # 1. Try Google Gemini API
        gemini_key = get_gemini_api_key()
        if gemini_key:
            from langchain_google_genai import ChatGoogleGenerativeAI
            gemini_models = ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"]
            gemini_errors = []
            
            # Try via LangChain library first
            for g_model in gemini_models:
                try:
                    llm = ChatGoogleGenerativeAI(
                        model=g_model,
                        google_api_key=gemini_key,
                        temperature=0.2
                    )
                    return LLMResponse(extract_text_content(llm.invoke(prompt_input)))
                except Exception as ex:
                    gemini_errors.append(f"langchain_{g_model} failed: {ex}")
            
            # Try via direct REST API fallback (important for keys starting with AQ.Ab that confuse the library)
            for g_model in gemini_models:
                try:
                    rest_content = call_gemini_rest(prompt_str, gemini_key, model=g_model)
                    return LLMResponse(rest_content)
                except Exception as ex:
                    gemini_errors.append(f"rest_{g_model} failed: {ex}")
                    
            errors.append(f"Gemini API Error (all models and fallback attempts failed): {'; '.join(gemini_errors)}")

        # 2. Try OpenRouter API
        openrouter_key = get_openrouter_api_key()
        if openrouter_key:
            try:
                # Do not override with "openrouter/free" which is invalid, use default free model
                content = call_openrouter(prompt_str, openrouter_key)
                return LLMResponse(content)
            except Exception as ex:
                errors.append(f"OpenRouter API Error: {ex}")

        # 3. Try Hugging Face API
        hf_key = get_huggingface_api_key()
        if hf_key:
            try:
                content = call_huggingface(prompt_str, hf_key)
                return LLMResponse(content)
            except Exception as ex:
                errors.append(f"HuggingFace API Error: {ex}")

        if errors:
            raise ValueError(" | ".join(errors))
        else:
            raise ValueError("No valid AI Provider key configured.")

def get_llm():
    load_api_keys()

    if not has_any_llm_key():
        raise ValueError("Required API key not found. Please configure api_keys/.env or environment variables.")

    return UnifiedLLM()
