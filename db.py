from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_PATH = "chroma_db"

def get_retriever():
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding
    )
    return db.as_retriever(search_kwargs={"k": 3})