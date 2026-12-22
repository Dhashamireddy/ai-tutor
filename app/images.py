import json
from . import config as C, llm


def load_index(path="data/images.json"):
    with open(path) as f:
        items = json.load(f)
    texts = [f"search_document: {i['title']}. {', '.join(i['keywords'])}. {i['description']}"
             for i in items]
    return items, llm.embed(texts)


def pick_image(question, reply, items, vectors, grounded):
    if not grounded:        # no picture for a refusal
        return None
    q, a = llm.embed(["search_query: " + question, "search_query: " + reply[:500]])
    scores = 0.6 * (vectors @ q) + 0.4 * (vectors @ a)
    text = (question + " " + reply).lower()
    for n, item in enumerate(items):
        scores[n] += 0.03 * any(k in text for k in item["keywords"])
    best = int(scores.argmax())
    if scores[best] < C.IMG_MIN_SIM:
        return None
    return {**items[best], "url": f"/static/images/{items[best]['filename']}",
            "score": round(float(scores[best]), 3)}