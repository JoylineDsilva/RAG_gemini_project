import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langgraph.graph import StateGraph
from typing import TypedDict, List
from google.oauth2 import service_account

# --- Load environment variables ---
load_dotenv()
DATA_DIR = os.getenv("DATA_DIR", "./data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
TOP_K = int(os.getenv("TOP_K", 3))

# --- Load credentials ---
SERVICE_ACCOUNT_PATH = r"D:\rag-gemini-project\key\rag-gemini-project-478114-cb42915c5c7e.json"
creds = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_PATH)

# --- Initialize embeddings ---
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    credentials=creds
)

# --- Load documents ---
def load_documents():
    loader = DirectoryLoader(DATA_DIR, glob="*.txt", loader_cls=TextLoader)
    return loader.load()

# --- Create vectorstore ---
def create_vectorstore(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    vectordb = Chroma.from_documents(docs, embeddings, persist_directory=CHROMA_DIR)
    vectordb.persist()
    return vectordb

# --- Workflow state ---
class AgentState(TypedDict):
    question: str
    context_docs: List[Document]
    answer: str
    retrieve: bool

# --- Workflow nodes ---
def plan_node(state: AgentState):
    question = state["question"]
    state["retrieve"] = True if "what" in question.lower() or "how" in question.lower() else False
    return state

def retrieve_node(state: AgentState):
    vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    results = vectordb.similarity_search(state["question"], k=TOP_K)
    state["context_docs"] = results if results else []
    return state

def answer_node(state: AgentState):
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0.3, credentials=creds)
    if state["context_docs"]:
        context = "\n".join([doc.page_content for doc in state["context_docs"]])
        prompt = f"Question: {state['question']}\n\nContext:\n{context}\n\nAnswer:"
    else:
        prompt = f"Answer this question comprehensively:\n{state['question']}"
    response = llm.invoke(prompt)
    state["answer"] = response.content
    return state

def reflect_node(state: AgentState):
    return state

# --- Workflow ---
def create_agent_workflow():
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("reflect", reflect_node)
    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "reflect")
    return graph.compile()

# --- Flask app ---
app = Flask(__name__)

# Load documents and vectorstore once
documents = load_documents()
if not os.path.exists(CHROMA_DIR) or not os.listdir(CHROMA_DIR):
    create_vectorstore(documents)

workflow = create_agent_workflow()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question")
    if not question:
        return jsonify({"answer": "❌ Please enter a question."})
    
    output = workflow.invoke({"question": question, "context_docs": [], "answer": ""})
    return jsonify({"answer": output["answer"]})

if __name__ == "__main__":
    app.run(debug=True)
