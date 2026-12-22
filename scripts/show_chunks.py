from app.extract import extract_pages
from app.chunker import chunk_pages

chunks = chunk_pages(extract_pages("Sound.pdf"))
with open("chunks.txt", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(f"--- {c['id']} | pages {c['pages']} | {c['section']}\n{c['text']}\n\n")
print(len(chunks), "chunks")