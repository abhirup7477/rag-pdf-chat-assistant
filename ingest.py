from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_PATH_1 = "data_folder_1/"
DATA_PATH_2 = "data_folder_2/"
CHROMA_PATH = "chroma_db"

# Load documents
loader1 = PyPDFDirectoryLoader(DATA_PATH_1)
loader2 = PyPDFDirectoryLoader(DATA_PATH_2)

documents = loader1.load() + loader2.load()

# Split
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Embeddings
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Store in DB
db = Chroma.from_documents(
    chunks,
    embedding,
    persist_directory=CHROMA_PATH
)

db.persist()

print("Ingestion complete!")