"""Use retrieved salon passages as context for Groq answer generation."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from the Render environment.")

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0.2,
    max_tokens=1024,
)


def generate_output(query, rag_retriever, llm_instance=llm, top_k=3):
    """Retrieve relevant passages and ask Groq to answer from that context."""
    results = rag_retriever.retrieve(query, top_k=top_k)

    if results:
        context = "\n\n".join(
            f"Source: {doc['metadata'].get('source', 'Salon knowledge')} "
            f"(page {doc['metadata'].get('page', 'unknown')})\n"
            f"{doc['document']}"
            for doc in results
        )
    else:
        context = ""

    prompt = f"""You are the helpful customer-service assistant for U Finn Unisex Salon.
Answer the customer's question using only the salon information in the context below.
If the context does not contain the answer, say you cannot confirm that detail and
suggest contacting the salon directly. Be friendly and concise. Do not invent prices,
services, timings, availability, or salon policies.

SALON KNOWLEDGE:
{context if context else 'No relevant salon information was retrieved.'}

CUSTOMER QUESTION:
{query}
"""

    answer = llm_instance.invoke(prompt)
    return answer.content
