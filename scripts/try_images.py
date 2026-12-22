from app import rag, store, images

chunks, vectors = store.load("test1")
items, image_vectors = images.load_index()

for q in ["How is sound produced by a school bell?", "How do we produce voice?",
          "What is an echo?", "What are compression and rarefaction?",
          "What is amplitude?"]:
    r = rag.answer(q, chunks, vectors)
    img = images.pick_image(q, r["answer"], items, image_vectors, r["grounded"])
    print(q, "->", (img["filename"], img["score"]) if img else None)