# PDF Question Answering with RAG and Gemini

This project implements a Retrieval-Augmented Generation (RAG) system to answer questions based on the content of a PDF file. It uses Google's Gemini models for generating embeddings and answering questions, `faiss` for efficient similarity search, and `PyPDF2` for PDF text extraction.

## Architecture

The system works in two main stages:

1.  **Indexing:** The `pdf-vector.py` script reads the text from a PDF, splits it into manageable chunks, and generates vector embeddings for each chunk using the `text-embedding-004` model from Google. These vectors are then stored in a `faiss` index for fast retrieval. The text chunks are saved in a `chunks.pkl` file.

2.  **Querying:** The `question-vector.py` script takes a user's question, generates its vector embedding, and uses the `faiss` index to find the most similar text chunks from the PDF. These relevant chunks are then provided to the `gemini-1.5-pro-latest` model along with the original question to generate a concise and context-aware answer.

![Architecture](image-1.png)

## Prerequisites

Before running the project, ensure you have the following Python libraries installed:

```bash
pip install google-generativeai faiss-cpu pypdf2 numpy python-dotenv
```

## Setup

1.  **API Key:** You need a Google API key to use the Gemini models.
    *   Get your key from [Google AI Studio](https://aistudio.google.com/app/apikey).
    *   Create a file named `.env` in the root of the project.
    *   Add your API key to the `.env` file like this:
        ```
        GOOGLE_API_KEY="YOUR_API_KEY_HERE"
        ```

## Usage

1.  **Generate the Vector Index:**

    Run the `pdf-vector.py` script to process the PDF and create the `faiss` index and chunk data.

    ```bash
    python pdf-vector.py
    ```

2.  **Ask a Question:**

    Run the `question-vector.py` script with your question. The script will then print the answer.

    ```bash
    python question-vector.py "Your question here"
    ```
