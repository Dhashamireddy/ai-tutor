import re

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEADING = re.compile(r"^\d{1,2}\.\d{1,2}(\.\d{1,2})?\s+[A-Z].{2,80}$")


def chunk_pages(pages, target=140, overlap=30):
    chunks, buf, section, new = [], [], "Introduction", 0   # buf: (sentence, page)

    def size(items):
        return sum(len(s.split()) for s, _ in items)

    def flush(keep_overlap=True):
        nonlocal buf, new
        if new:   # never save a chunk that is only overlap
            chunks.append({"id": f"c{len(chunks):03d}",
                           "text": " ".join(s for s, _ in buf),
                           "pages": sorted({p for _, p in buf}),
                           "section": section})
        tail = []
        if keep_overlap:
            for item in reversed(buf):
                if size(tail) >= overlap or size([item] + tail) > overlap * 1.5:
                    break
                tail.insert(0, item)
        buf, new = tail, 0

    def add(paragraph, page):
        nonlocal new
        for sentence in SENTENCE_END.split(" ".join(paragraph)):
            words = sentence.split()
            for i in range(0, len(words), target):   # splits very long sentences
                buf.append((" ".join(words[i:i + target]), page))
                new += 1
                if size(buf) >= target:
                    flush()

    for p in pages:
        para = []
        for line in p["text"].split("\n"):
            if HEADING.match(line):
                add(para, p["page"])
                para = []
                flush(keep_overlap=False)   # don't mix sections
                section = line
            else:
                para.append(line)
        add(para, p["page"])
    flush()
    return chunks
    