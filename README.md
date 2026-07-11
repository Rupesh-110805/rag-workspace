# RAG Workspace

This project answers questions about documents in `data/source_docs` using a local
ChromaDB vector store and Google's current GenAI SDK. The RAG stages are explicit
so you can inspect chunking, retrieval, context construction, and prompting.

## Architecture

1. `src/ingest.py` reads source files, including EPUB, and splits them into
   stable, source-based chunks.
2. `src/pipeline.py` embeds and upserts each chunk into the persistent ChromaDB
   collection in `chroma_db`.
3. The pipeline embeds the question, asks ChromaDB for the three closest chunks,
   prints them, joins their text into a custom prompt, and sends that prompt to
   Gemini's `gemini-embedding-2` and `gemini-2.5-flash` models.
4. `main.py` runs the pipeline.

## Quick start

1. Create your local configuration:

```powershell
Copy-Item .env.example .env
```

2. Set `GEMINI_API_KEY` in `.env` before running the complete RAG pipeline.
   Chunk extraction and local ChromaDB setup work without it; Gemini is required
   when embedding documents, embedding the question, or generating the answer.
3. Sync the locked dependencies and run the RAG pipeline:

```powershell
uv sync
uv run python main.py
```

The default question asks for an explanation of *Alice in the Borderland* based
only on the EPUB stored in `data/source_docs`.

Repeated runs use stable chunk IDs and Chroma upserts, so document ingestion does
not create duplicate-key errors.
