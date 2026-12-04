from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

import requests

DB_PATH = "chroma_db"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings
)

OLLAMA_URL = "http://localhost:11434/api/generate"


def ask_question(query):

    docs = db.similarity_search(
        query,
        k=4
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Answer only using the context.

Context:
{context}

Question:
{query}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        }
    )

    answer = response.json()["response"]

    return {
        "answer": answer,
        "sources": [
            doc.metadata.get("source", "Unknown")
            for doc in docs
        ]
    }
