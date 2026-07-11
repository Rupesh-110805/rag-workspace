import os
from typing import Any, List

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.ingest import load_and_chunk_documents
from src.storage import init_chroma_collection

EMBEDDING_MODEL = "gemini-embedding-2"
GENERATION_MODEL = "gemini-3.5-flash"
EMBEDDING_DIMENSION = 768
QUESTION = "What is Alice in the Borderland about?"

question = input("Enter your question about Alice in the Borderland: ").strip()
if not question:
    question = QUESTION


def embed_texts(client: genai.Client, texts: List[str]) -> List[List[float]]:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[
            types.Content(parts=[types.Part(text=text)])
            for text in texts
        ],
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION,
        ),
    )
    return [embedding.values for embedding in response.embeddings]


def ingest_chunks(chunks: List[Any], collection: Any, client: genai.Client) -> None:
    texts = [chunk.text for chunk in chunks]
    embeddings = embed_texts(client, texts)

    collection.upsert(
        ids=[chunk.node_id for chunk in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[chunk.metadata for chunk in chunks],
    )


def get_missing_chunks(chunks: List[Any], collection: Any) -> List[Any]:
    existing = collection.get(
        ids=[chunk.node_id for chunk in chunks],
        include=[],
    )
    existing_ids = set(existing["ids"])
    return [chunk for chunk in chunks if chunk.node_id not in existing_ids]


def retrieve_context(
    question: str,
    collection: Any,
    client: genai.Client,
    result_count: int = 3,
) -> str:
    query_embedding = embed_texts(client, [question])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=result_count,
        include=["documents", "metadatas", "distances"],
    )
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not documents:
        raise ValueError("No relevant chunks were found in ChromaDB.")

    context_blocks = []
    print("Retrieved chunks:")
    for rank, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances), start=1
    ):
        source = metadata.get("source", "unknown source")
        chunk_index = metadata.get("chunk_index", "unknown")
        print(f"{rank}. {source}, chunk {chunk_index}, distance {distance:.4f}")
        print(f"{document}\n")
        context_blocks.append(
            f"[Source: {source}, chunk: {chunk_index}]\n{document}"
        )

    return "\n\n".join(context_blocks)


def build_prompt(question: str, context: str) -> str:
    return f"""You are a helpful assistant answering questions about Alice in the Borderland.
Use only the supplied context. If the context does not contain the answer, say so.

Context:
{context}

Question: {question}

Answer:"""


def run_pipeline() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not found in .env")

    client = genai.Client(api_key=api_key)
    collection, _ = init_chroma_collection(
        persist_dir="chroma_db",
        collection_name="rag_documents",
    )
    chunks = load_and_chunk_documents()
    if not chunks:
        raise ValueError("No source document chunks were found to ingest.")

    missing_chunks = get_missing_chunks(chunks, collection)
    if missing_chunks:
        ingest_chunks(missing_chunks, collection, client)
        print(f"Upserted {len(missing_chunks)} new chunks into ChromaDB.")
    else:
        print(f"Reusing {len(chunks)} chunks already stored in ChromaDB.")

    context = retrieve_context(question, collection, client)
    prompt = build_prompt(question, context)
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    print("Response:")
    print(response.text)


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()
