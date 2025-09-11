from typing import Dict, List, Optional
import faiss
import numpy as np
import pickle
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
        self.index = None
        self.chunks = None
        self.metadata = None
        self.total_pages = None

    @log_step("Loading knowledge base")
    def load_knowledge_base(self) -> bool:
        """Load the existing vector store and chunks."""
        try:
            self.index = faiss.read_index("vectors.index")
            with open("chunks.pkl", "rb") as f:
                data = pickle.load(f)
            self.chunks = data['chunks']
            self.metadata = data['metadata']
            self.total_pages = data['total_pages']
            return True
        except Exception as e:
            self.log.error(f"Failed to load knowledge base: {str(e)}")
            return False

    @log_step("Searching context")
    def search_context(self, query_vector: np.ndarray, top_k: int = 3) -> List[Dict]:
        """Search for relevant context using the query vector."""
        scores, indices = self.index.search(query_vector.astype('float32'), top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append({
                'text': self.chunks[idx],
                'page': self.metadata[idx]['estimated_page'],
                'score': float(score)
            })
        return results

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
