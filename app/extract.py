import re
import pymupdf

# whole lines that are only headers, footers or page numbers
NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def _clean(text):
    out = []
    for line in (l.strip() for l in text.splitlines()):
        if not line or NOISE.match(line):
            continue
        if out and line == out[-1]:
            continue
        if out and out[-1].startswith("Fig.") and line.startswith(out[-1]):
            out[-1] = line          # keep only the full caption
            continue
        out.append(line)
    text = "\n".join(out)
    # repairs specific to this PDF (mention them in your README)
    text = re.sub(r"= 1\nv\nT\b", "ν = 1/T", text)
    return text.replace("n (Greek letter, nu)", "ν (Greek letter, nu)")

def extract_pages(pdf_path):
    """Return [{"page": 1, "text": "..."}, ...]."""
    pages = []
    try:
        # "with" closes the file, so Windows lets us delete it later
        with pymupdf.open(pdf_path) as doc:
            for number, page in enumerate(doc, start=1):
                mid = page.rect.width / 2
                blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text only
                # left column first, then right; top to bottom in each
                blocks.sort(key=lambda b: (b[0] >= mid - 20, b[1], b[0]))
                text = _clean("\n".join(b[4] for b in blocks))
                if text:
                    pages.append({"page": number, "text": text})
    except Exception as e:
        raise ValueError(f"Could not read PDF: {e}") from e

    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No extractable text. Is this a scanned PDF?")
    return pages