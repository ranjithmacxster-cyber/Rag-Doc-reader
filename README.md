# Local RAG (Retrieval-Augmented Generation) System

A fully offline, local AI Q&A system over PDF documents. It uses a local LLM (via Ollama) and never sends your data to any cloud.

This project implements a hybrid retrieval pipeline (Semantic Search + BM25 + Cross-Encoder) for highly accurate answers.

## 🌟 Features

*   **100% Local & Private:** No API keys, no data leaves your machine.
*   **FastAPI Backend:** Clean, well-documented REST API.
*   **Hybrid Retrieval:**
    1.  **Semantic Search:** ChromaDB with `all-MiniLM-L6-v2` embeddings.
    2.  **Keyword Search:** BM25 re-ranking.
    3.  **Neural Re-ranking:** `bge-reranker-base` cross-encoder.
*   **Source Citations:** Answers include the source file name and page number.
*   **Easy Ingestion:** Upload PDFs via API or CLI.

## 🛠️ Prerequisites

1.  **Python 3.9+**
2.  **Ollama** installed on your machine.
    *   Download from: [https://ollama.com/download](https://ollama.com/download)

## 🚀 Setup & Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Rag-local
```

### 2. Install Python Dependencies

It is recommended to use a virtual environment.

```bash
pip install -r requirements.txt
```

### 3. Pull the Local LLM

We use `tinyllama` by default as it is lightweight (~637MB RAM). You can change this in `app/config.py` if you have more RAM (e.g., to `llama3` or `phi3`).

Open a terminal and run:

```bash
ollama run tinyllama
```

> **Note:** Keep Ollama running in the background while using this application.

## 🏃‍♂️ Running the Application

There are two main steps to use the system: Ingesting your data and running the API.

### Step 1: Ingesting a PDF (CLI Method)

You need to load your PDFs into the vector database before asking questions.

1.  Place your PDF inside the `data/pdfs/` directory (create it if it doesn't exist).
2.  Run the ingest script from the `app/` directory:

```bash
cd app
python ingest.py ../data/pdfs/your_document.pdf
```
*(If you run `python ingest.py` without arguments, it looks for `../data/pdfs/sample.pdf` by default).*

### Step 2: Starting the Server

From inside the `app/` directory, start the FastAPI server:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.

## 📖 API Usage

Once the server is running, you can interact with it via your browser or tools like Postman/cURL.

### 1. Interactive Documentation (Swagger UI)

Visit: **http://localhost:8000/docs**

Here you can test all endpoints directly from your browser.

### 2. Ask a Question

**Endpoint:** `GET /ask?q=your_question`

**Example:**
`http://localhost:8000/ask?q=What is the main topic of the document?`

**Response:**
```json
{
  "answer": "The document is about...",
  "sources": [
    {
      "source": "your_document.pdf",
      "page": 3
    }
  ]
}
```

### 3. Ingest PDF via API

**Endpoint:** `POST /ingest`

Upload a `.pdf` file using `multipart/form-data`. The system will automatically chunk, embed, and store it in ChromaDB.

## 📁 Project Structure

```text
Rag-local/
├── app/
│   ├── config.py    # Central configuration (models, paths, chunk sizes)
│   ├── ingest.py    # PDF loading, chunking, and ChromaDB insertion
│   ├── main.py      # FastAPI server and endpoints
│   └── rag.py       # Core retrieval pipeline and LLM interaction
├── data/
│   ├── db/          # ChromaDB persistent storage (auto-created)
│   └── pdfs/        # Uploaded PDFs stored here (auto-created)
├── .gitignore       # Git ignore rules
└── requirements.txt # Python dependencies
```

## ⚙️ Configuration

You can easily tweak the system by editing `app/config.py`:

*   `OLLAMA_MODEL`: Change the LLM (e.g., `llama3`, `phi3`). Make sure you have pulled it via Ollama first!
*   `CHUNK_SIZE` / `CHUNK_OVERLAP`: Adjust how PDFs are split.
*   `SEMANTIC_TOP_K` / `FINAL_TOP_K`: Adjust how many document chunks are retrieved and sent to the LLM.

## 📝 License

This project is open-source and available under the MIT License.
