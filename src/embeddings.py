# src/embeddings.py
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List

class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        # returns list of embedding vectors (lists) suitable for vector DB insertion
        embs = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return [e.tolist() for e in embs]

    def embed_text(self, text: str) -> List[float]:
        return self.model.encode([text], convert_to_numpy=True)[0].tolist()

    def cosine_sim(self, a: List[float], b: List[float]) -> float:
        a = np.array(a).reshape(1, -1)
        b = np.array(b).reshape(1, -1)
        # avoid importing sklearn in many places — use numpy dot
        num = float(np.dot(a, b.T))
        denom = float((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)
        return num / denom
