import json, os
import numpy as np
from . import config as C, llm


def _dir(topic_id):
    if not topic_id.isalnum():          # blocks paths like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def build(topic_id, chunks):
    texts = ["search_document: " + c["text"] for c in chunks]
    vectors = np.vstack([llm.embed(texts[i:i + 16]) for i in range(0, len(texts), 16)])
    d = _dir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w") as f:
        json.dump(chunks, f)
    np.save(os.path.join(d, "vectors.npy"), vectors)


def load(topic_id):
    d = _dir(topic_id)
    path = os.path.join(d, "chunks.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f), np.load(os.path.join(d, "vectors.npy"))