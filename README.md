# DocLLamaParser

A beautiful terminal-based Retrieval-Augmented Generation (RAG) chatbot using LangChain, LlamaParse for high-fidelity PDF parsing (tables, charts, layout), and Chroma for vector storage.

## Features
- **High-fidelity PDF Parsing:** Extracts tables, graphs, and images accurately using LlamaCloud API.
- **Local Embeddings:** Uses HuggingFace `all-MiniLM-L6-v2` locally to ensure no API rate limits are hit during document ingestion.
- **Terminal UI:** Built with `rich` for a cyberpunk aesthetic terminal simulation.
- **Interactive Commands:**
  - `/load <filepath>`: Ingests documents into the Chroma DB.
  - `/list`: See indexed files.
  - `/clear`: Clear chat history.
  - `/dbreset`: Resets the local vector database.
  - `/provider`: Switch between LLMs (gemini, openai, ollama).

## Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt` (and `sentence-transformers`).
3. Copy `.env.example` to `.env` and fill in your API keys (Google Gemini, LlamaCloud, etc.).
4. Run `python app.py`.
