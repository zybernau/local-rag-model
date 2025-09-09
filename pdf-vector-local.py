import ollama
import faiss
import numpy as np
from PyPDF2 import PdfReader

MODEL_NAME = "nomic-embed-text:v1.5"
PDF_PATH = "cv-rajamohan.m_test.pdf"

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks, current, count = [], [], 0
    for w in words:
        current.append(w)
        count += len(w) + 1
        if count >= chunk_size:
            chunks.append(" ".join(current))
            current, count = [], 0
    if current:
        chunks.append(" ".join(current))
    return chunks

def get_embedding_ollama(text):
    response = ollama.embeddings(model=MODEL_NAME, prompt=text)
    return np.array(response["embedding"], dtype="float32")

def create_faiss_index(chunks):
    vectors = [get_embedding_ollama(c) for c in chunks]
    mat = np.vstack(vectors)
    index = faiss.IndexFlatL2(mat.shape[1])
    index.add(mat)
    return index, chunks

if __name__ == "__main__":
    text = extract_text_from_pdf(PDF_PATH)
    chunks = chunk_text(text)
    index, chunk_store = create_faiss_index(chunks)

    query = "who is rajamohan?"
    q_vec = get_embedding_ollama(query).reshape(1, -1)
    D, I = index.search(q_vec, k=3)
    for i, idx in enumerate(I[0]):
        print(f"Score: {D[0][i]} | Text: {chunk_store[idx]}")
