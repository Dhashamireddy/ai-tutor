import os
import httpx
import numpy as np
from . import config as C

PROVIDER = os.getenv("PROVIDER", "ollama")
GEMINI = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_CHAT = os.getenv("GEMINI_CHAT", "gemini-3.5-flash-lite")
GEMINI_EMBED = os.getenv("GEMINI_EMBED", "gemini-embedding-2")


class ModelError(Exception):
    """The model service failed."""


def _post(url, payload, headers=None):
    try:
        r = httpx.post(url, json=payload, headers=headers, timeout=180)
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        raise ModelError(f"HTTP {e.response.status_code}: {e.response.text[:500]}") from e
    except httpx.HTTPError as e:
        raise ModelError(f"Could not connect: {e}") from e
    return r.json()


def _gemini(model, method, payload):
    key = os.getenv("GEMINI_API_KEY", "")
    return _post(f"{GEMINI}/{model}:{method}", payload, {"x-goog-api-key": key})


def _gemini_text(t):
    # this embedding model expects its own task prefixes
    return (t.replace("search_query: ", "task: search result | query: ", 1)
             .replace("search_document: ", "title: none | text: ", 1))


def embed(texts):
    if PROVIDER == "gemini":
        data = _gemini(GEMINI_EMBED, "batchEmbedContents", {"requests": [
            {"model": f"models/{GEMINI_EMBED}",
             "content": {"parts": [{"text": _gemini_text(t)}]},
             "outputDimensionality": 768} for t in texts]})
        rows = [e["values"] for e in data["embeddings"]]
    else:
        rows = _post(f"{C.OLLAMA_URL}/api/embed",
                     {"model": C.EMBED_MODEL, "input": texts})["embeddings"]
    m = np.array(rows, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


def chat(system, user):
    if PROVIDER == "gemini":
        data = _gemini(GEMINI_CHAT, "generateContent", {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}]})
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError) as e:
            raise ModelError("The model returned no answer") from e
    data = _post(f"{C.OLLAMA_URL}/api/chat", {
        "model": C.CHAT_MODEL, "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}]})
    return data["message"]["content"].strip()