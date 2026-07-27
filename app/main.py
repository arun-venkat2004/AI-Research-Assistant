from fastapi import FastAPI, UploadFile, File, Query
import os
import shutil
import fitz

from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

# ===========================
# Load Environment Variables
# ===========================

load_dotenv()   # Loads .env locally, Railway uses its own environment variables

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise Exception("GROQ_API_KEY not found in .env file")

# ===========================
# FastAPI App
# ===========================
app = FastAPI(title="AI Research Assistant")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Welcome to AI Research Assistant!"
    }


# ===========================
# Upload PDF
# ===========================
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        return {
            "message": "File uploaded successfully",
            "filename": file.filename
        }

    except Exception as e:
        return {"error": str(e)}


# ===========================
# Read PDF
# ===========================
@app.get("/read-pdf")
def read_pdf():

    try:
        file_path = os.path.join(
            UPLOAD_FOLDER,
            "Arunthamizhan_V_Resume (2).pdf"
        )

        doc = fitz.open(file_path)

        text = ""

        for page in doc:
            text += page.get_text()

        doc.close()

        return {
            "text": text
        }

    except Exception as e:
        return {"error": str(e)}


# ===========================
# Create Embeddings
# ===========================
@app.get("/create-embeddings")
def create_embeddings():

    try:

        file_path = os.path.join(
            UPLOAD_FOLDER,
            "Arunthamizhan_V_Resume (2).pdf"
        )

        doc = fitz.open(file_path)

        text = ""

        for page in doc:
            text += page.get_text()

        doc.close()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_text(text)

        embedding = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        Chroma.from_texts(
            texts=chunks,
            embedding=embedding,
            persist_directory="chroma_db"
        )

        return {
            "message": "Embeddings created successfully",
            "chunks": len(chunks)
        }

    except Exception as e:
        return {"error": str(e)}


# ===========================
# Ask Questions
# ===========================
@app.get("/ask")
def ask(question: str = Query(...)):

    try:

        embedding = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        db = Chroma(
            persist_directory="chroma_db",
            embedding_function=embedding
        )

        retriever = db.as_retriever(
            search_kwargs={"k": 3}
        )

        llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    temperature=0
)

        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff"
        )

        result = qa.invoke({
            "query": question
        })

        return {
            "question": question,
            "answer": result["result"]
        }

    except Exception as e:
        return {
            "error": str(e)
        }