# AstraDB Cloud RAG

## What it does

Organisations using AI document search face a painful trade-off: local vector stores can't persist across sessions or scale horizontally, while most managed solutions lock you into a single cloud vendor. This project solves that with a fully cloud-native RAG pipeline — users upload any PDF, embeddings are stored in DataStax AstraDB (a serverless Cassandra-backed vector database), and questions are answered by Mistral-7B via HuggingFace Inference. The system measures and displays retrieval quality (similarity scores, chunk count, context length) on every response, making it auditable by default.

## Architecture

| Component | Choice | Reason |
|---|---|---|
| Vector database | DataStax AstraDB | Serverless, free tier, Cassandra-backed; embeddings persist across sessions and scale to millions of vectors |
| LLM inference | Mistral-7B-Instruct v0.2 (HuggingFace Endpoint) | Strong instruction-following; free Inference API tier; no OpenAI dependency |
| Embeddings | `all-MiniLM-L6-v2` (local HuggingFace) | No embedding API cost; runs on CPU |
| Frontend | Streamlit | Rapid deployment to Streamlit Cloud with zero server config |
| RAG chain | LangChain LCEL | Clean retriever → prompt → LLM pipe; easy to swap components |

AstraDB was chosen over ChromaDB/FAISS specifically to demonstrate cloud-native vector persistence — the same collection survives service restarts and can be queried from any client.

## How to run

**Prerequisites:** Python 3.10+, [AstraDB account](https://astra.datastax.com) (free), [HuggingFace account](https://huggingface.co) (free)

```bash
# 1. Clone and enter repo
git clone https://github.com/harshgarg020695-glitch/astradb-cloud-rag
cd astradb-cloud-rag

# 2. Create virtual environment
python -m venv venv && source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env — see variable table below
```

**Environment variables:**

| Variable | Required | Where to get it |
|---|---|---|
| `ASTRA_DB_API_ENDPOINT` | Yes | AstraDB console → your database → Connect |
| `ASTRA_DB_APPLICATION_TOKEN` | Yes | AstraDB console → your database → Token Management |
| `ASTRA_DB_KEYSPACE` | Yes | Default: `default_keyspace` |
| `ASTRA_COLLECTION` | Yes | Any name, e.g. `my_pdf_rag` |
| `HF_TOKEN` | Yes | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `HF_MODEL` | No | Default: `mistralai/Mistral-7B-Instruct-v0.2` |

```bash
# 5. Run locally
streamlit run app_streamlit.py
```

**For Streamlit Cloud deployment:** Connect this repo and set all env vars above in the Streamlit Cloud Secrets panel (Settings → Secrets).

## Live demo

Live app: https://astradb-cloud-rag-harshgarg.streamlit.app
