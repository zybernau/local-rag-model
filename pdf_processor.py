from typing import Tuple, List, Dict, Any
import PyPDF2
import numpy as np
import chromadb
import google.generativeai as genai
import os
from dotenv import load_dotenv
from chromadb.utils import embedding_functions

# Load environment variables
load_dotenv()

# Configure Google AI
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class PDFProcessor:
    def __init__(self):
        self.embedding_model = "models/text-embedding-004"
        self.llm_model = "gemini-1.5-pro-latest"
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        # Create or get the collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="pdf_chunks",
            metadata={"hnsw:space": "cosine"}
        )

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

    def store_in_chroma(self, chunks: List[str], embeddings: List[List[float]],
                      metadata: List[Dict], total_pages: int) -> None:
        """Store chunks and embeddings in ChromaDB."""
        try:
            # Get existing IDs
            existing_data = self.collection.peek()
            if existing_data and existing_data['ids']:
                # Delete existing documents
                self.collection.delete(ids=existing_data['ids'])
        except Exception as e:
            print(f"Warning during cleanup: {str(e)}")

        # Add documents with their embeddings and metadata
        chunk_ids = [f"chunk_{i}" for i in range(len(chunks))]
        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            metadatas=[{**meta, 'total_pages': total_pages} for meta in metadata],
            ids=chunk_ids
        )    def query_chroma(self, query_embedding: List[float], n_results: int = 3) -> Dict[str, Any]:
        """Query the ChromaDB collection."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results

    def process_pdf(self, pdf_path: str) -> bool:
        """Process a PDF file and store in ChromaDB."""
        try:
            # Extract text
            text, total_pages = self.extract_text_from_pdf(pdf_path)

            # Create chunks
            chunks, chunk_metadata = self.create_chunks(text, total_pages)

            # Get embeddings
            embeddings = self.get_embeddings(chunks)

            # Store in ChromaDB
            self.store_in_chroma(chunks, embeddings.tolist(), chunk_metadata, total_pages)

            return True
        except Exception as e:
            print(f"Error processing PDF: {str(e)}")
            return False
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
