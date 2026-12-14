"""Gemini query embeddings and ChromaDB semantic retrieval.

This module loads only the persisted ChromaDB collection and creates query
embeddings through Gemini. It does not load Sentence Transformers or PDFs.
"""

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
VECTOR_STORE_PATH = BACKEND_DIR / "Ufinn_RAG_Chatbot" / "VectorStore"
COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768

load_dotenv(BACKEND_DIR / ".env")


class EmbeddingManager:
    """Generate query vectors using Gemini's retrieval-query task type."""

    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model_name = model_name
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from the Render environment.")
        self.client = genai.Client(api_key=api_key)

    def generate_embedding(self, text):
        response = self.client.models.embed_content(
            model=self.model_name,
            contents=text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=EMBEDDING_DIMENSION,
            ),
        )
        return response.embeddings[0].values


class VectorStoreManager:
    """Connect to the existing persistent ChromaDB database."""

    def __init__(self, persist_directory=None, collection_name=COLLECTION_NAME):
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory or VECTOR_STORE_PATH)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except Exception as error:
            raise RuntimeError(
                "ChromaDB collection is missing. Run `python backend/ingestion.py` "
                "locally with GEMINI_API_KEY, then deploy the updated VectorStore."
            ) from error

        metadata = self.collection.metadata or {}
        stored_model = metadata.get("embedding_model")
        stored_dimension = metadata.get("embedding_dimension")
        if stored_model != EMBEDDING_MODEL or stored_dimension != EMBEDDING_DIMENSION:
            raise RuntimeError(
                "The ChromaDB collection was not built with the configured Gemini "
                "embedding model. Re-run backend/ingestion.py and deploy the rebuilt VectorStore."
            )

    def count(self):
        return self.collection.count()


class RAGRetriever:
    def __init__(self, vector_store, embedding_manager):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query, top_k=5, score_threshold=0.0):
        query = query.strip()
        if not query or self.vector_store.collection.count() == 0:
            return []

        query_embedding = self.embedding_manager.generate_embedding(query)
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.vector_store.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved_docs = []
        if results.get("documents") and results["documents"][0]:
            ids = results["ids"][0]
            metadatas = results["metadatas"][0]
            documents = results["documents"][0]
            distances = results["distances"][0]

            for rank, (doc_id, metadata, document, distance) in enumerate(
                zip(ids, metadatas, documents, distances), start=1
            ):
                # Chroma cosine distance is 1 - cosine similarity.
                similarity_score = 1.0 - float(distance)
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        "id": doc_id,
                        "metadata": metadata or {},
                        "document": document,
                        "distance": float(distance),
                        "similarity_score": similarity_score,
                        "rank": rank,
                    })

        return retrieved_docs


# These objects are initialized when the API starts. No PDF parsing or local
# embedding model is loaded here; only ChromaDB and the Gemini API client.
embedding_manager = EmbeddingManager()
vector_store = VectorStoreManager()
rag_retriever = RAGRetriever(vector_store, embedding_manager)
