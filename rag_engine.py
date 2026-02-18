import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
import tempfile

# Load environment variables
load_dotenv()

# Configuration
GROQ_MODEL = "llama-3.1-8b-instant"
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_STORE_PATH = "./faiss_db"

def load_document(file):
    """Loads a PDF file and returns a list of documents."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file.read())
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        documents = loader.load()
    finally:
        os.remove(temp_path)
    
    return documents

def split_text(documents):
    """Splits documents into smaller chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_vector_store(chunks):
    """Creates a FAISS vector store from document chunks."""
    # Use Ollama for embeddings (still local and fast enough for embeddings)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    # Create vector store
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    return vector_store

def get_qa_chain(vector_store):
    """Creates a QA chain using the vector store and Groq LLM."""
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    return qa_chain
