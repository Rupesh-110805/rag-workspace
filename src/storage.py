from pathlib import Path
from typing import Any, List, Tuple

import chromadb
from chromadb.config import Settings


def init_chroma_collection(
    persist_dir: str = "chroma_db",
    collection_name: str = "rag_documents",
    embedding_function=None,
) -> Tuple[Any, chromadb.Client]:
    if embedding_function is None:
        raise ValueError("An embedding_function is required to initialize ChromaDB.")

    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=str(persist_path),
    )
    client = chromadb.Client(settings=settings)
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function,
    )
    return collection, client


def ingest_documents_to_chroma(documents: List[Any], collection: Any) -> Any:
    ids = []
    texts = []
    metadatas = []

    for idx, document in enumerate(documents):
        ids.append(f"doc_{idx}")
        text = (
            document.get_text()
            if hasattr(document, "get_text")
            else getattr(document, "text", "")
        )
        texts.append(text)
        metadatas.append(getattr(document, "extra_info", {}) or {})

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
    )
    collection.persist()
    return collection
