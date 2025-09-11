from typing import Tuple, List, Dict
import PyPDF2
import numpy as np
import faiss
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Google AI
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class PDFProcessor:
    def __init__(self):
        self.embedding_model = "models/text-embedding-004"
        # self.llm_model = "gemini-1.5-pro-latest"
        self.llm_model = "gemini-2.5-pro"

    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[str, int]:
        """Extract text from PDF and return text and total pages."""
        with open(pdf_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            total_pages = len(pdf_reader.pages)
            page_texts = []

            for page in pdf_reader.pages:
                page_texts.append(page.extract_text())

            return ''.join(page_texts), total_pages

    def create_chunks(self, text: str, total_pages: int) -> Tuple[List[str], List[Dict]]:
        """Create text chunks with metadata."""
        chunks = []
        chunk_metadata = []
        chunk_size = 500
        stride = 400

        for i in range(0, len(text), stride):
            chunk_text = text[i:i + chunk_size]
            chunks.append(chunk_text)

            # Estimate page number
            estimated_page = min((i // (len(text) // total_pages)) + 1, total_pages)
            chunk_metadata.append({
                'start_pos': i,
                'estimated_page': estimated_page
            })

        return chunks, chunk_metadata

    def get_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Get embeddings for chunks using Google's embedding model."""
        embeddings = []
        for chunk in chunks:
            response = genai.embed_content(
                model=self.embedding_model,
                content=chunk,
                task_type="RETRIEVAL_DOCUMENT"
            )
            embeddings.append(response['embedding'])
        return np.array(embeddings)

    def create_vector_store(self, embeddings: np.ndarray) -> faiss.IndexFlatIP:
        """Create and return a FAISS index."""
        index = faiss.IndexFlatIP(768)  # embedding dimension
        index.add(embeddings.astype('float32'))
        return index

    def save_vector_store(self, index: faiss.IndexFlatIP, chunks: List[str],
                         metadata: List[Dict], total_pages: int) -> None:
        """Save the vector store and related data."""
        faiss.write_index(index, "vectors.index")
        with open("chunks.pkl", "wb") as f:
            pickle.dump({
                'chunks': chunks,
                'metadata': metadata,
                'total_pages': total_pages
            }, f)

    def process_pdf(self, pdf_path: str) -> bool:
        """Process a PDF file and create the vector store."""
        try:
            # Extract text
            text, total_pages = self.extract_text_from_pdf(pdf_path)

            # Create chunks
            chunks, chunk_metadata = self.create_chunks(text, total_pages)

            # Get embeddings
            embeddings = self.get_embeddings(chunks)

            # Create and save vector store
            index = self.create_vector_store(embeddings)
            self.save_vector_store(index, chunks, chunk_metadata, total_pages)

            return True
        except Exception as e:
            print(f"Error processing PDF: {str(e)}")
            return False

    def get_answer(self, question: str) -> str:
        """Generate an answer using the LLM."""
        try:
            model = genai.GenerativeModel(self.llm_model)
            response = model.generate_content(question)
            return response.text
        except Exception as e:
            print(f"Error generating answer: {str(e)}")
            return None
