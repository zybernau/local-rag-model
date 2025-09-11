import faiss
# import openai
import google.generativeai as genai
import numpy as np
import pickle
import os
from dotenv import load_dotenv

load_dotenv()

# Set your Google API key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


def ask_question(question):
    # Check if vector files exist
    if not os.path.exists("vectors.index") or not os.path.exists("chunks.pkl"):
        print("❌ Error: Vector database not found!")
        print("🔧 Please run 'pdf-vector.py' first to create the database.")
        return None

    try:
        # Load saved data
        index = faiss.read_index("vectors.index")
        with open("chunks.pkl", "rb") as f:
            data = pickle.load(f)

        chunks = data['chunks']
        metadata = data['metadata']
        total_pages = data['total_pages']

        # Get question embedding
        response = genai.embed_content(model="models/text-embedding-004", content=question, task_type="RETRIEVAL_QUERY")
        query_vector = np.array(response['embedding']).reshape(1, -1)

        # Search similar chunks
        scores, indices = index.search(query_vector.astype('float32'), 3)

        # Build context with page information
        context_parts = []
        for idx in indices[0]:
            chunk_text = chunks[idx]
            page_num = metadata[idx]['estimated_page']
            context_parts.append(f"[Page {page_num}]: {chunk_text}")

        context = '\n\n'.join(context_parts)

        # Get answer from Gemini with page context
        # gemini modals - gemini-2.0-flash, gemini-2.5-pro, gemini-1.5-pro-latest
        model = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content(
            f"You are answering questions about a {total_pages}-page document. When providing answers, mention page numbers when relevant."
            f"Context: {context}\n\nQuestion: {question}\n\nAnswer based on the context:"
        )
        return response.text

    except Exception as e:
        print(f"❌ Error processing question: {str(e)}")
        return None