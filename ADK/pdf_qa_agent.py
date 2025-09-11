from typing import Dict, List, Optional, Any
import chromadb
import numpy as np
import os
from dotenv import load_dotenv
from dataclasses import dataclass
from functools import wraps
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

def log_step(description: str):
    """Decorator to log agent steps"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger.info(f"Starting: {description}")
            result = func(*args, **kwargs)
            logger.info(f"Completed: {description}")
            return result
        return wrapper
    return decorator

@dataclass
class SearchResult:
    text: str
    page: int
    score: float

class PDFQAAgent:
    """Agent for PDF Question Answering using RAG"""

    def __init__(self):
        # Initialize ChromaDB client
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name="pdf_chunks",
            metadata={"hnsw:space": "cosine"}
        )
        self.total_pages = None

    @log_step("Loading knowledge base")
    def load_knowledge_base(self) -> bool:
        """Load the existing vector store metadata."""
        try:
            # Get the first item's metadata to extract total_pages
            results = self.collection.peek(limit=1)
            if results['metadatas']:
                self.total_pages = results['metadatas'][0]['total_pages']
            return True
        except Exception as e:
            logger.error(f"Failed to load knowledge base: {str(e)}")
            return False

    @log_step("Searching context")
    def search_context(self, query_vector: List[float], top_k: int = 3) -> List[Dict]:
        """Search for relevant context using the query vector."""
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k
        )

        context_results = []
        for i in range(len(results['ids'][0])):
            context_results.append({
                'text': results['documents'][0][i],
                'page': results['metadatas'][0][i]['estimated_page'],
                'score': float(results['distances'][0][i])
            })
        return context_results

    @log_step("Formatting context")
    def format_context(self, context_chunks: List[Dict]) -> str:
        """Format the context chunks for the LLM."""
        context_parts = []
        for chunk in context_chunks:
            context_parts.append(f"[Page {chunk['page']}]: {chunk['text']}")
        return "\n\n".join(context_parts)

    @log_step("Generating answer")
    def generate_answer(self, question: str, context: str) -> str:
        """Generate an answer using the LLM."""
        prompt = (
            f"You are answering questions about a {self.total_pages}-page document. "
            f"When providing answers, mention page numbers when relevant.\n\n"
            f"Context: {context}\n\n"
            f"Question: {question}\n\n"
            f"Answer based on the context:"
        )
        return prompt
