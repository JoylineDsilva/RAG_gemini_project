# src/vectorstore.py
import os
from chromadb import Client
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from typing import List, Dict, Any

class ChromaStore:
    def __init__(self, persist_directory: str, embedding_function=None, collection_name: str = "rag_collection"):
        os.makedirs(persist_directory, exist_ok=True)
        self.client = Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_directory))
        self.collection_name = collection_name
        # create or get collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception:
            # create collection — requires an embedding function or embeddings on insert
            self.collection = self.client.create_collection(name=collection_name)

        # if user supplied an embedding function, we can use it; otherwise code will add embeddings directly
        self.embedding_function = embedding_function

    def add_documents(self, docs: List[Dict[str, Any]]):
        # docs: list of {"id": str, "text": str, "metadata": {} , "embedding": [float] (optional)}
        ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        metas = [d.get("metadata", {}) for d in docs]
        embs = [d.get("embedding") for d in docs]
        # chroma requires embeddings if no embedding_function attached
        if any(e is None for e in embs) and self.embedding_function is None:
            raise RuntimeError("Embeddings missing and no embedding function provided.")
        if any(e is None for e in embs):
            # compute embeddings via provided function
            embs = self.embedding_function(texts)
        self.collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=embs)

    def query(self, query_embedding: List[float], n_results: int = 3):
        res = self.collection.query(query_embeddings=[query_embedding], n_results=n_results, include=["documents", "metadatas", "distances"])
        # normalize
        hits = []
        if res and "documents" in res and len(res["documents"]) > 0:
            docs = res["documents"][0]
            metas = res["metadatas"][0]
            dists = res.get("distances", [[]])[0]
            for d, m, dist in zip(docs, metas, dists):
                hits.append({"document": d, "metadata": m, "distance": dist})
        return hits
