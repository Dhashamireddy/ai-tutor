import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")

TOP_K = int(os.getenv("TOP_K", "4"))                   # chunks retrieved per question
MIN_SIM = float(os.getenv("MIN_SIM", "0.64"))          # starting guess, tuned later
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.70")) # starting guess, tuned later
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", "data")