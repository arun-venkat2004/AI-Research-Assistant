# AI Research Assistant

A FastAPI-based AI Research Assistant that allows users to upload PDF documents, generate embeddings using HuggingFace, store them in ChromaDB, and ask questions using the Groq LLM with LangChain RetrievalQA.

## Features

- Upload PDF documents
- Read PDF content
- Generate vector embeddings
- Store embeddings in ChromaDB
- Ask questions about uploaded PDFs using AI

## Tech Stack

- FastAPI
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Groq LLM
- PyMuPDF (fitz)

## Project Structure

```
AI-Research-Assistant/
│
├── app/
│   └── main.py
├── .env.example
├── .gitignore
├── README.md
```

## Installation

```bash
git clone https://github.com/arun-venkat2004/AI-Research-Assistant.git

cd AI-Research-Assistant

python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file and add:

```env
GROQ_API_KEY=YOUR_GROQ_API_KEY
```

## Run the project

```bash
uvicorn app.main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

## API Endpoints

- POST `/upload`
- GET `/read-pdf`
- GET `/create-embeddings`
- GET `/ask`

## Author

Arunthamizhan V
