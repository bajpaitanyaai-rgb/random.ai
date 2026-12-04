import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_PATH = "data/docs"
DB_PATH = "chroma_db"

documents = []

for file in os.listdir(DATA_PATH):

    if file.endswith(".pdf"):

        loader = PyPDFLoader(
            os.path.join(DATA_PATH, file)
        )

        documents.extend(
            loader.load()
        )

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(
    documents
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_PATH
)

print("✅ Documents indexed successfully")