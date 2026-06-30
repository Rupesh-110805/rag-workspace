import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("No OpenAI API key found in environment. Copy .env.example to .env and set OPENAI_API_KEY.")
    exit(1)

print("Environment looks good. This is a placeholder example for RAG.")

# Minimal pseudo-code to show the flow:
# 1. Load documents
# # from local files or a dataset
# 2. Create embeddings (sentence-transformers or OpenAI)
# 3. Insert embeddings into a vectorstore (faiss, chromadb)
# 4. Query vectorstore for similar docs
# 5. Pass retrieved docs + user query to an LLM (OpenAI/Anthropic or local)

# Implementations depend on which providers you use. See README for next steps.
