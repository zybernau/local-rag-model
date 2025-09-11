import streamlit as st
import os
from ADK.pdf_qa_agent import PDFQAAgent
from ADK.pdf_processor import PDFProcessor
import google.generativeai as genai
import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure the page
st.set_page_config(
    page_title="PDF Question Answering with ADK",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'agent' not in st.session_state:
    st.session_state.agent = PDFQAAgent()
if 'processor' not in st.session_state:
    st.session_state.processor = PDFProcessor()

# Title and description
st.title("📚 PDF Question Answering with ADK")
st.markdown("""
This application uses the Agentic Development Kit (ADK) framework to provide
question answering capabilities for PDF documents using RAG (Retrieval Augmented Generation).
""")

# Sidebar
with st.sidebar:
    st.header("📂 Document Upload")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded_file:
        if not os.path.exists("vectors.index") or st.button("Re-process PDF"):
            with st.spinner("Processing PDF..."):
                # Save the uploaded file
                with open(uploaded_file.name, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Process the PDF
                if st.session_state.processor.process_pdf(uploaded_file.name):
                    st.success("PDF processed successfully!")
                else:
                    st.error("Error processing PDF")

# Main content area
try:
    # Try to load the knowledge base
    if st.session_state.agent.load_knowledge_base():
        has_data = True
    else:
        has_data = False
except Exception as e:
    has_data = False
    st.error(f"Error loading knowledge base: {str(e)}")

if has_data:

    st.header("❓ Ask a Question")
    question = st.text_input("Enter your question about the document:")

    if st.button("Get Answer"):
        if question:
            with st.spinner("Finding answer..."):
                # Get question embedding
                response = genai.embed_content(
                    model="models/text-embedding-004",
                    content=question,
                    task_type="RETRIEVAL_QUERY"
                )
                query_vector = response['embedding']

                # Get relevant context
                context_chunks = st.session_state.agent.search_context(query_vector)
                context = st.session_state.agent.format_context(context_chunks)

                # Generate prompt
                prompt = st.session_state.agent.generate_answer(question, context)

                # Get answer
                answer = st.session_state.processor.get_answer(prompt)

                # Display answer
                st.markdown("### Answer")
                st.write(answer)

                # Display sources
                st.markdown("### Sources")
                for chunk in context_chunks:
                    with st.expander(f"Page {chunk['page']} (Score: {chunk['score']:.3f})"):
                        st.write(chunk['text'])
        else:
            st.warning("Please enter a question.")
else:
    st.info("Please upload a PDF document to begin.")
