# src/app.py
import os
from .agent import RAGAgent

def run_cli():
    agent = RAGAgent()
    # ingest if no index exists (safe to call multiple times)
    agent.ingest_folder()
    print("\nRAG Gemini Agent (type 'exit' to quit)\n")
    while True:
        q = input("Question: ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break
        plan = agent.plan(q)
        retr = agent.retrieve(plan)
        ans = agent.answer(q, retr["context"])
        verdict = agent.reflect(plan["question"], ans["answer"], retr["query_emb"], retr["hits"])
        print("\n--- ANSWER ---\n")
        print(ans["answer"])
        print("\n--- REFLECTION ---\n")
        print(verdict)
        print("\n")

if __name__ == "__main__":
    run_cli()
