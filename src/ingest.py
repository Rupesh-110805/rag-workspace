from pathlib import Path
from typing import List

from llama_index import Document, SimpleDirectoryReader, TokenTextSplitter


def load_and_chunk_documents(
    source_dir: str = "data/source_docs",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Document]:
    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Source directory not found: {source_path.resolve()}")

    documents = SimpleDirectoryReader(str(source_path)).load_data()
    splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: List[Document] = []

    for document in documents:
        text = document.get_text() if hasattr(document, "get_text") else getattr(document, "text", "")
        split_texts = splitter.split_text(text)
        for idx, text_chunk in enumerate(split_texts):
            chunks.append(
                Document(
                    text=text_chunk,
                    extra_info={
                        "source": getattr(document, "extra_info", {}).get("source", ""),
                        "chunk_id": idx,
                    },
                )
            )

    return chunks
