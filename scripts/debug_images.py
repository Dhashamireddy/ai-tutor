from app import rag, store, images, config as C

C.IMG_MIN_SIM = 0      # show the best score even when it's low
chunks, vectors = store.load("test1")
items, image_vectors = images.load_index()

for q in ["How is sound produced by a school bell?",
          "What happens when you pluck a stretched rubber band?",
          "Which part of a sitar or drum vibrates?",
          "What is amplitude?"]:
    r = rag.answer(q, chunks, vectors)
    img = images.pick_image(q, r["answer"], items, image_vectors, True)
    print(q)
    print("  grounded:", r["grounded"], "| best chunk:", round(r["hits"][0][1], 2))
    print("  image:", img["filename"], img["score"])
    print("  answer:", r["answer"])