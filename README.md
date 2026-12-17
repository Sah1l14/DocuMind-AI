# DocuMind AI - Local Document Intelligence Assistant

DocuMind AI is a local document intelligence application that allows users to upload multiple PDF files, search their contents, and retrieve relevant answers with document and page references.

## Features

- Upload and process multiple PDF documents.
- Extract readable text and page information.
- Split documents into overlapping text chunks.
- Generate local text embeddings using Sentence Transformers.
- Perform semantic search using FAISS.
- Perform keyword search using BM25.
- Combine semantic and keyword retrieval.
- Rerank retrieved passages using a CrossEncoder model.
- Remove duplicate and highly similar passages.
- Display relevant document and page references.
- Monitor CPU and RAM usage.

## Technology Stack

- Python
- Streamlit
- PyPDF
- LangChain Text Splitters
- Sentence Transformers
- FAISS CPU
- BM25
- CrossEncoder
- NumPy
- psutil

## Project Structure

```text
DocuMind-AI/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|
|-- src/
|   |-- pdf_processor.py
|   |-- text_splitter.py
|   |-- vector_store.py
|   |-- qa_engine.py
|
|-- documents/
|-- data/
|-- models/
|-- screenshots/
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sah1l14/DocuMind-AI.git
cd DocuMind-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## How It Works

1. Upload one or more PDF documents.
2. Extract readable text and page information.
3. Split extracted text into smaller overlapping chunks.
4. Generate local embeddings for the chunks.
5. Build a FAISS vector index and BM25 keyword index.
6. Retrieve relevant passages for a user's question.
7. Rerank retrieved passages using a CrossEncoder.
8. Remove highly similar passages and select relevant results.
9. Display relevant information with document and page references.

## Screenshots

### Application Dashboard

![DocuMind AI Dashboard](screenshots/dashboard.png)

### Question Answering and Document Sources

![DocuMind AI Question Answering](screenshots/qa_result.png).

## Current Implementation and Limitations

The current implementation provides local PDF retrieval and extractive question answering using semantic search, keyword retrieval, reranking, and source references.

The following features are not currently implemented:

- LLM-based natural-language answer generation.
- Conversational memory for follow-up questions.
- OCR for scanned PDF documents.
- Word and PowerPoint document processing.
- User authentication.
- FastAPI backend.
- Docker or AWS deployment.

The application retrieves and combines relevant document passages instead of generating original answers with an LLM.

## Privacy and Model Execution

- Embedding generation, retrieval, and reranking run locally after the required models have been downloaded.
- Initial model downloads use Hugging Face.
- No external LLM API key is required.
- Uploaded PDFs are processed using temporary files.
- Generated FAISS index files are excluded from Git.

## Future Improvements

- Local LLM integration.
- Conversation-aware question answering.
- OCR support for scanned documents.
- DOCX and PPTX support.
- Retrieval evaluation and hallucination checks.
- FastAPI backend.
- Docker deployment.
- Cloud storage and monitoring.

## Author

AI Internship Project - DocuMind AI
