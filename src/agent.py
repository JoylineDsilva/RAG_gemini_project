# src/agent.py
import os
import glob
from typing import Dict, Any, List
from .embeddings import Embedder
from .vectorstore import ChromaStore
from .gemini_client import generate_text
from .config import DATA_DIR, CHROMA_DIR, TOP_K, REFLECT_SIM_THRESHOLD

# Agent nodes: plan -> retrieve -> answer -> reflect

class RAGAgent:
    def __init__(self, embed_model_name: str = None):
        self.embedder = Embedder(embed_model_name) if embed_model_name else Embedder()
        # initialize vector DB and pass embedding function for on-the-fly embeddings if needed
        self.vstore = ChromaStore(persist_directory=CHROMA_DIR, embedding_function=self.embedder.embed_texts)

    def ingest_folder(self, folder: str = DATA_DIR):
        files = glob.glob(os.path.join(folder, "*.txt"))
        if not files:
            print("[INGEST] No .txt files found in data/. Create files and retry.")
            return
        docs = []
        for i, fp in enumerate(files):
            with open(fp, "r", encoding="utf-8") as f:
                txt = f.read().strip()
            docs.append({
                "id": f"doc_{i}",
                "text": txt,
                "metadata": {"source": os.path.basename(fp)}
            })
        # embedder will be used inside add_documents if embeddings missing
        self.vstore.add_documents(docs)
        print(f"[INGEST] Indexed {len(docs)} documents.")

    def plan(self, question: str) -> Dict[str, Any]:
        print("[PLAN] Creating plan for question.")
        return {"question": question, "top_k": TOP_K, "need_retrieval": True}

    def retrieve(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        q = plan["question"]
        q_emb = self.embedder.embed_text(q)
        hits = self.vstore.query(q_emb, n_results=plan.get("top_k", TOP_K))
        context = "\n\n".join([f"Source: {h['metadata'].get('source')}\n{h['document']}" for h in hits])
        print(f"[RETRIEVE] Retrieved {len(hits)} documents.")
        return {"hits": hits, "context": context, "query_emb": q_emb}

    def answer(self, question: str, context: str) -> Dict[str, Any]:
        prompt = f"You are a helpful assistant. Use the context to answer the question.\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nProvide a concise answer and cite sources."
        print("[ANSWER] Sending prompt to Gemini (or configured generative endpoint).")
        resp = generate_text(prompt, max_output_tokens=300)
        return {"answer": resp, "prompt": prompt}

    def reflect(self, question: str, answer: str, query_emb: List[float], hits: List[Dict[str, Any]]):
        a_emb = self.embedder.embed_text(answer)
        sim_q_a = self.embedder.cosine_sim(query_emb, a_emb)
        doc_sims = []
        for h in hits:
            d_emb = self.embedder.embed_text(h["document"])
            doc_sims.append(self.embedder.cosine_sim(query_emb, d_emb))
        avg_doc_sim = sum(doc_sims)/len(doc_sims) if doc_sims else 0.0
        is_relevant = sim_q_a > REFLECT_SIM_THRESHOLD and avg_doc_sim > 0.05
        verdict = {"sim_q_a": sim_q_a, "avg_doc_sim": avg_doc_sim, "is_relevant": is_relevant}
        print("[REFLECT] Reflection:", verdict)
        return verdict
