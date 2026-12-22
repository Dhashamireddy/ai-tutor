import httpx
import numpy as np
from . import config as C


class ModelError(Exception):
    """Ollama is off, too slow, or returned an error."""


def _post(path, payload, timeout):
    try:
        r = httpx.post(f"{C.OLLAMA_URL}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise ModelError(f"Model service failed: {e}") from e
    return r.json()


def embed(texts):
    """Turn a list of texts into unit-length vectors, one row per text."""
    data = _post("/api/embed", {"model": C.EMBED_MODEL, "input": texts}, 120)
    m = np.array(data["embeddings"], dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


def chat(system, user):
    """Ask the chat model one question and return its reply."""
    data = _post("/api/chat", {
        "model": C.CHAT_MODEL,
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }, 180)
    return data["message"]["content"].strip()