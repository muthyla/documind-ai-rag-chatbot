
from pypdf import PdfReader


def extract_text_from_pdf(uploaded_file):
    """Extract text and page numbers from an uploaded PDF."""

    reader = PdfReader(uploaded_file)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append({
                "text": text,
                "page": page_number
            })

    return documents

def split_into_chunks(documents, chunk_size=2000, chunk_overlap=200):
    """Split extracted PDF text into smaller chunks."""

    chunks = []

    for document in documents:
        text = document["text"]
        page = document["page"]

        start = 0

        while start < len(text):
            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page
                })

            start += chunk_size - chunk_overlap

    return chunks

import os
import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()
def get_google_api_key():
    load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            pass

    return api_key

def create_vector_store(chunks):
    """Convert chunks into embeddings and store them in FAISS."""

    api_key = get_google_api_key()

    if not api_key:
        raise ValueError("Google API key not found in .env")

    embeddings_model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    texts = [chunk["text"] for chunk in chunks]

    vectors = embeddings_model.embed_documents(texts)

    vectors = np.array(vectors, dtype="float32")

    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index, chunks, embeddings_model

def retrieve_relevant_chunks(question, index, chunks, embeddings_model, top_k=4):
    """Find the most relevant PDF chunks for a question."""

    question_vector = embeddings_model.embed_query(question)

    question_vector = np.array(
        [question_vector],
        dtype="float32"
    )

    faiss.normalize_L2(question_vector)

    scores, indices = index.search(question_vector, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(score)
            })

    return results

from langchain_google_genai import ChatGoogleGenerativeAI


def generate_answer(question, retrieved_chunks):
    """Generate an answer using retrieved PDF content."""

    if not retrieved_chunks:
        return {
            "answer": "I couldn't find relevant information in your documents.",
            "sources": []
        }

    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\n[Page {chunk['page']}]\n"
            f"{chunk['text']}\n"
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=get_google_api_key(),
        temperature=0.2
    )

    prompt = f"""
    You are a helpful document question-answering assistant.

    Answer the user's question using ONLY the provided document context.

    If the answer is not available in the context,
    clearly say that the information was not found.

    Mention the source page numbers in your answer.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    response = llm.invoke(prompt)

    sources = sorted({
        chunk["page"] for chunk in retrieved_chunks
    })

    answer_text = response.text
    return {"answer": answer_text, "sources": sources}
