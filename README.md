RAG Workspace — Quickstart

This workspace is a lightweight scaffold to learn Retrieval-Augmented Generation (RAG).

What’s included
- `requirements.txt`: pip packages to install (latest releases).
- `environment.yml`: conda-friendly environment spec.
- `.env.example`: safe API key placeholders.
- `src/example_rag.py`: minimal starter showing how to wire a vectorstore + LLM.

Quick start (recommended)
1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and fill in API keys.
3. Run the example:

```powershell
python src/example_rag.py
```

Notes
- Packages are listed without pinned versions to fetch the latest stable releases. To pin after installing, run `pip freeze > requirements.txt`.
- If you prefer conda, use `environment.yml` to create an env: `conda env create -f environment.yml`.

If you want, I can now create the venv, install packages, and pin exact versions.