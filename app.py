import streamlit as st
import os
from question_vector import ask_question
from pdf_vector import pdf_to_vectors

st.set_page_config(page_title="PDF Question Answering", page_icon="📄", layout="wide")

st.title("📄 PDF Question Answering with Gemini")

st.sidebar.header("Controls")
uploaded_file = st.sidebar.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    if not os.path.exists("vectors.index") or st.sidebar.button("Re-process PDF"):
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())
        with st.spinner("Processing PDF... This may take a moment."):
            pdf_to_vectors(uploaded_file.name)
        st.sidebar.success("PDF processed successfully!")

if os.path.exists("vectors.index"):
    st.header("Ask a Question")
    question = st.text_input("Enter your question:")

    if st.button("Get Answer"):
        if question:
            with st.spinner("Finding answer..."):
                answer = ask_question(question)
                st.write(answer)
        else:
            st.warning("Please enter a question.")
else:
    st.warning("Please upload a PDF file to begin.")

st.sidebar.info(
    "To use this app, upload a PDF file and wait for it to be processed. "
    "Then, you can ask questions about the content of the PDF."
)
