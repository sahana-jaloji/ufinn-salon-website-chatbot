# U Finn Salon RAG – ChromaDB + Gemini Embeddings

This version preserves the original ChromaDB vector store and
`RecursiveCharacterTextSplitter`. The only AI embedding-provider change is
from the local HuggingFace Sentence Transformers model to Gemini's embedding
API. Groq remains responsible for generating the final answer.

## Backend structure

- `backend/ingestion.py`: loads PDFs, splits them with
  `RecursiveCharacterTextSplitter`, calls Gemini with `RETRIEVAL_DOCUMENT`,
  and stores vectors and text in ChromaDB. Run manually when PDFs change.
- `backend/retrieval.py`: loads the persisted ChromaDB collection and embeds
  each customer question with Gemini using `RETRIEVAL_QUERY`.
- `backend/generation.py`: sends retrieved passages and the question to Groq.
- `backend/app.py`: FastAPI routes used by the website.

## 1. Install dependencies locally

Use Python 3.11 and run these commands from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Configure API keys

Copy `backend/.env.example` to `backend/.env` and add your real keys:

```env
GEMINI_API_KEY=your_real_gemini_key
GROQ_API_KEY=your_real_groq_key
GROQ_MODEL=openai/gpt-oss-20b
```

Use a Groq model currently enabled for your account. Never commit `.env`.

## 3. Rebuild the ChromaDB collection

The old collection contains HuggingFace Sentence Transformers vectors. Those
vectors cannot be mixed with Gemini vectors. Run this once to recreate the
`pdf_documents` collection using Gemini:

```powershell
python backend/ingestion.py
```

The script keeps the same `Knowledge/` PDF folder, 500-character chunks,
50-character overlap, `RecursiveCharacterTextSplitter`, ChromaDB persistent
folder, and collection name. It deletes and rebuilds only the old collection.

After successful ingestion, the existing `backend/Ufinn_RAG_Chatbot/VectorStore`
folder contains the new Gemini-based ChromaDB data. Keep this generated folder
in the deployment repository so Render can load it.

## 4. Test the backend locally

From the project root:

```powershell
$env:PYTHONPATH = "backend"
uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/health`. It should report the indexed passage
count. Test `POST http://127.0.0.1:8000/chat` with JSON:

```json
{"message":"What services does the salon offer?"}
```

## 5. Render deployment

- Build command: `pip install -r requirements.txt`
- Start command: `PYTHONPATH=backend uvicorn app:app --host 0.0.0.0 --port $PORT`
- Add `GEMINI_API_KEY`, `GROQ_API_KEY`, and optionally `GROQ_MODEL` in Render's
  environment settings.
- Do not run `ingestion.py` as the Render start command. The PDF ingestion and
  document embedding work is done locally; Render only loads ChromaDB and uses
  Gemini for each query embedding.
- Push the rebuilt `backend/Ufinn_RAG_Chatbot/VectorStore` folder to the
  repository before deploying. Do not push `backend/.env`.

## Memory design

- `sentence-transformers` was removed, so the API no longer loads the local
  HuggingFace model or its PyTorch model weights.
- PDF loading and recursive splitting happen only when `ingestion.py` is run,
  not when FastAPI starts.
- Ingestion sends embeddings in small batches and adds records to ChromaDB in
  bounded batches.
- Render loads the ChromaDB collection and a lightweight Gemini API client;
  Gemini computes query embeddings remotely.
- This reduces model memory substantially, but actual Render RAM usage must
  still be checked from the deployed service because ChromaDB, Python, and the
  web server also consume memory.
