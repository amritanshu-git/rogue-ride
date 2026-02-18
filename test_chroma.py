from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
import chromadb
import pydantic

print(f"ChromaDB Version: {chromadb.__version__}")
print(f"Pydantic Version: {pydantic.__version__}")

try:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    print("Embeddings initialized.")
    
    # Try initializing Chroma
    vector_store = Chroma(
        collection_name="test_collection",
        embedding_function=embeddings,
        persist_directory="./chroma_db_test"
    )
    print("Chroma initialized successfully.")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
