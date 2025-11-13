RAG Gemini AI Assistant

A Retrieval-Augmented Generation (RAG) AI Assistant using Google Gemini embeddings and LangChain, capable of answering questions based on local document data. The project also includes a web interface powered by Flask to interact with the AI agent.

Features

✅ Supports natural language questions on any topic, not limited to a predefined domain.

✅ Integrates LangChain, Chroma vectorstore, and Google Gemini LLM for document retrieval and answer generation.

✅ Retrieves relevant documents from a local ./data directory.

✅ Generates high-quality, context-aware answers using Gemini embeddings.

✅ Clean web frontend with real-time question answering.

✅ Handles cases when no relevant documents are found and still provides AI-generated answers.

Requirements

Python 3.10+

Google Cloud service account with Generative AI API enabled

Packages (install via pip install -r requirements.txt):

flask
python-dotenv
langchain
langchain-google-genai
langchain-community
google-auth

Setup

Clone the repository

git clone <your-repo-url>
cd rag-gemini-project


Create and activate virtual environment

python -m venv .venv
.venv\Scripts\activate   # Windows
source .venv/bin/activate  # macOS/Linux


Install dependencies

pip install -r requirements.txt


Add your Google Cloud service account key

Place your JSON key in key/ folder (example: rag-gemini-project-478114-cb42915c5c7e.json)

Set environment variable (optional, if using the code’s credentials loading it’s handled automatically):

set GOOGLE_APPLICATION_CREDENTIALS=key\rag-gemini-project-478114-cb42915c5c7e.json


Add documents for AI retrieval

Place .txt files in ./data directory.

These files will be used to create embeddings and serve as context for your AI answers.

Usage
Run the AI Agent via CLI
python main.py


You’ll be prompted to enter a question.

The agent will retrieve relevant documents if necessary and generate a detailed answer.

Run the Web Frontend (Flask)

Ensure your main.py includes:

from flask import Flask, render_template, request, jsonify
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"answer": "❌ Please enter a question."})
    output = workflow.invoke({"question": question, "context_docs": [], "answer": ""})
    return jsonify({"answer": output["answer"]})

if __name__ == "__main__":
    app.run(debug=True)


Place the frontend HTML in templates/index.html.

Start Flask:

python main.py


Open http://127.0.0.1:5000/ in your browser.

Ask any question and see the AI-generated answer.

Project Structure
rag-gemini-project/
│
├── data/                       # Your document files (.txt)
├── chroma_db/                  # Vectorstore database (auto-generated)
├── key/                        # Google Cloud service account JSON
├── templates/                  # Flask HTML templates
│   └── index.html
├── main.py                     # Main AI agent and Flask server
├── requirements.txt            # Python dependencies
└── .env                        # Environment variables

Notes / Recommendations

If you encounter authentication errors:

Ensure the service account JSON exists at the correct path.

Ensure your Google Cloud project has Generative AI API enabled.

You can set credentials in code using:

creds = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_PATH)


Chroma warning:

LangChainDeprecationWarning: The class `Chroma` was deprecated in LangChain 0.2.9.


You can update to langchain-chroma package to future-proof your project.

If no relevant docs are found, the AI will generate answers based only on the question.

Improvements / Future Work

Implement a chat-like interface with conversation history.

Add PDF and Word document loader for broader data ingestion.

Use streaming responses from Gemini for real-time answer display.

Deploy as a web application with user authentication for multiple users.