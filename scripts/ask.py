from app import extract, chunker, store, rag

store.build("test1", chunker.chunk_pages(extract.extract_pages("Sound.pdf")))
chunks, vectors = store.load("test1")

while q := input("\nQuestion (Enter to quit): ").strip():
    r = rag.answer(q, chunks, vectors)
    for i, score in r["hits"]:
        print(f"  {score:.2f} {chunks[i]['id']} {chunks[i]['section']}")
    print(r["answer"])