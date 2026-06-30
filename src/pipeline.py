import os

from dotenv import load_dotenv
from llama_index.embeddings import GeminiEmbedding
from llama_index.llms import Gemini

from ingest import load_and_chunk_documents
from storage import init_chroma_collection, ingest_documents_to_chroma


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not found in .env")

    llm = Gemini(api_key=api_key, model="gemini-pro-1.5")
    embed_model = GeminiEmbedding(api_key=api_key)

    collection, client = init_chroma_collection(
        persist_dir="chroma_db",
        collection_name="rag_documents",
        embedding_function=embed_model.embed_query,
    )

    chunks = load_and_chunk_documents()
    if chunks:
        ingest_documents_to_chroma(chunks, collection)
        print(f"Loaded {len(chunks)} chunks into ChromaDB.")
    else:
        print("No documents found to ingest.")

    query = "Give me a short summary of the documents in storage."
    results = collection.query(query_texts=[query], n_results=3)
    print("Query results:")
    print(results)


if __name__ == "__main__":
    main()
