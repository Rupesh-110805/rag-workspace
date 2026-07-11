from typing import Any, Tuple

import chromadb


def init_chroma_collection(
    persist_dir: str = "chroma_db",
    collection_name: str = "rag_documents",
) -> Tuple[Any, chromadb.Client]:
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name=collection_name)
    return collection, client
