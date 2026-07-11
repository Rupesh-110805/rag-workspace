from pathlib import Path
import re
from typing import List

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import TokenTextSplitter
from llama_index.core.schema import TextNode
from llama_index.readers.file import EpubReader


def _chunk_id(source_name: str, chunk_index: int) -> str:
    stem = Path(source_name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "document"
    return f"{slug}-{chunk_index:04d}"


def load_and_chunk_documents(
    source_dir: str = "data/source_docs",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[TextNode]:
    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Source directory not found: {source_path.resolve()}")

    documents = SimpleDirectoryReader(
        input_dir=str(source_path),
        file_extractor={".epub": EpubReader()},
    ).load_data()
    splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: List[TextNode] = []

    for document in documents:
        text = document.get_text() if hasattr(document, "get_text") else getattr(document, "text", "")
        document_metadata = dict(
            getattr(document, "metadata", {}) or getattr(document, "extra_info", {}) or {}
        )
        source_name = str(
            document_metadata.get("file_name")
            or document_metadata.get("file_path")
            or "document"
        )
        split_texts = splitter.split_text(text)
        for idx, text_chunk in enumerate(split_texts):
            chunks.append(
                TextNode(
                    id_=_chunk_id(source_name, idx),
                    text=text_chunk,
                    metadata={
                        **document_metadata,
                        "source": Path(source_name).name,
                        "chunk_index": idx,
                    },
                )
            )

    return chunks
