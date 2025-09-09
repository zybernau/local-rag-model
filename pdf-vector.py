import faiss
import google.generativeai as genai
import PyPDF2
import numpy as np
import pickle
import os
from dotenv import load_dotenv

load_dotenv()

# Set your Google API key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
MODEL_NAME = "models/text-embedding-004"
# PDF_PATH = "v0.1_State_of_AI_in_Business_2025_Report.pdf"
PDF_PATH = "cv-rajamohan.m_test.pdf"

def pdf_to_vectors(pdf_path):
    # Read PDF
    print(f"📄 Reading PDF: {pdf_path}")
    with open(pdf_path, 'rb') as f:
        pdf_reader = PyPDF2.PdfReader(f)
        total_pages = len(pdf_reader.pages)

        # Extract text from each page separately
        page_texts = []
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            page_texts.append({
                'text': page_text,
                'page_number': page_num + 1
            })

        # Combine all text for chunking
        text = ''.join([p['text'] for p in page_texts])

    print(f"📊 Total pages: {total_pages}")
    print(f"📊 Total text length: {len(text):,} characters")
    print(f"📊 Average characters per page: {len(text) // total_pages:,}")

    # Create chunks with page tracking
    chunks = []
    chunk_metadata = []

    for i in range(0, len(text), 400):
        chunk_text = text[i:i + 500]
        chunks.append(chunk_text)

        # Estimate which page this chunk belongs to
        estimated_page = min((i // (len(text) // total_pages)) + 1, total_pages)
        chunk_metadata.append({
            'start_pos': i,
            'estimated_page': estimated_page
        })

    print(f"✂️  Created {len(chunks)} chunks")

    # Get embeddings from Google
    print("🔄 Getting embeddings from Google...")
    embeddings = []
    for i, chunk in enumerate(chunks):
        print(f"Processing {i + 1}/{len(chunks)}")
        response = genai.embed_content(model=MODEL_NAME, content=chunk, task_type="RETRIEVAL_DOCUMENT")
        embeddings.append(response['embedding'])

    # Create FAISS index
    print("🗂️  Creating FAISS index...")
    embeddings = np.array(embeddings)
    index = faiss.IndexFlatIP(768)  # Google's text-embedding-004 is 768 dimensions
    index.add(embeddings.astype('float32'))

    # Save to files
    print("💾 Saving to files...")
    faiss.write_index(index, "vectors.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump({
            'chunks': chunks,
            'metadata': chunk_metadata,
            'total_pages': total_pages
        }, f)

    print("✅ Vector database created successfully!")
    print(f"📁 Files saved: vectors.index, chunks.pkl")
    print(f"📊 Vector shape: {embeddings.shape}")
    print(f"🔢 Sample vector (first 5 dims): {embeddings[0][:5]}")

    return embeddings, chunks


# Usage
if __name__ == "__main__":
    # Convert PDF to vectors (run this once)
    pdf_file = "cv-rajamohan.m_test.pdf"  # Change to your PDF file
    embeddings, chunks = pdf_to_vectors(pdf_file)

    print("\n🎉 Setup complete! Now you can run 'ask_questions.py' to chat with your PDF!")