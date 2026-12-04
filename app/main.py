from fastapi import FastAPI
from pydantic import BaseModel

from app.rag import ask_question

app = FastAPI()


class ChatRequest(BaseModel):
    query: str


@app.get("/")
def home():

    return {
        "message": "RAG Running"
    }


@app.post("/chat")
def chat(req: ChatRequest):

    return ask_question(
        req.query
    )