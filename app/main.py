import os, tempfile, uuid
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from . import config as C, extract, chunker, store, rag, images, llm

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
image_index = None   # built on first use


@app.exception_handler(llm.ModelError)
def model_down(request, exc):
    print(f"ModelError (provider={llm.PROVIDER}): {exc}", flush=True)
    return JSONResponse({"detail": "The model is unavailable. Please try again shortly."}, 503)


def get_images():
    global image_index
    if image_index is None:
        image_index = images.load_index()
    return image_index


def get_topic(topic_id):
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
def upload(file: UploadFile):
    data = file.file.read(C.MAX_PDF_MB * 1024 * 1024 + 1)
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This is not a PDF file")

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "upload.pdf")
        with open(path, "wb") as f:
            f.write(data)
        try:
            pages = extract.extract_pages(path)
        except ValueError as e:
            raise HTTPException(422, str(e))

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")
    topic_id = uuid.uuid4().hex[:12]
    store.build(topic_id, chunks)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


class ChatIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    topicId: str
    question: str = Field(min_length=2, max_length=500)


@app.post("/chat")
def chat(body: ChatIn):
    chunks, vectors = get_topic(body.topicId)
    result = rag.answer(body.question, chunks, vectors)
    items, image_vectors = get_images()
    image = images.pick_image(body.question, result["answer"], items,
                              image_vectors, result["grounded"])
    sources = [{"chunk": chunks[i]["id"], "pages": chunks[i]["pages"], "score": round(s, 3)}
               for i, s in result["hits"]] if result["grounded"] else []
    return {"answer": result["answer"], "image": image, "sources": sources}


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    get_topic(topic_id)
    return [{**i, "url": f"/static/images/{i['filename']}"} for i in get_images()[0]]