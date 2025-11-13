# src/config.py
import os
from dotenv import load_dotenv

load_dotenv()
import os
import os

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"D:\rag-gemini-project\key\rag-gemini-project-478114-cb42915c5c7e.json"

print(os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))

DATA_DIR = os.getenv("DATA_DIR", "../data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "../chroma_db")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# Gemini / Google Generative API settings (replace with your values)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "your-gemini-model-id")  # e.g. text-bison-001 or gemini-1.5
GEMINI_ENDPOINT = os.getenv("GEMINI_ENDPOINT", "https://generativelanguage.googleapis.com/v1beta2/models/{model}:generate")

TOP_K = int(os.getenv("TOP_K", "3"))
REFLECT_SIM_THRESHOLD = float(os.getenv("REFLECT_SIM_THRESHOLD", "0.18"))
