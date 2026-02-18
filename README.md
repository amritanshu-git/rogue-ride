# AI Document Q&A System

A local RAG (Retrieval Augmented Generation) application that allows you to chat with your PDF documents using AI.

## Features
- **Local Privacy**: Runs entirely on your machine using Ollama.
- **RAG Architecture**: Retrieves relevant context from your documents to answer questions accurately.
- **Modern Stack**: Built with Python, LangChain, Streamlit, and ChromaDB.

## Prerequisites
1. **Python 3.10+** installed.
2. **Ollama** installed and running.
   - Run `ollama serve` in a separate terminal.
   - Pull the required models: `ollama pull llama3.2` and `ollama pull nomic-embed-text`.

## Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/amritanshu-git/ai-doc.git
   cd ai-doc
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
1. Make sure Ollama is running.
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Open your browser to the URL shown (usually http://localhost:8501).
4. Upload a PDF and start asking questions!
