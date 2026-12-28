
# AI Knowledge Agent – RAG

An AI-powered Knowledge Assistant built using Python, FastAPI, OpenAI and FAISS.

The application allows users to upload PDF documents and ask questions based on their content. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information and generate answers with page-level citations.

## Features

- PDF document upload and text extraction.
- Document chunking with page-level metadata.
- OpenAI text embeddings.
- FAISS vector database for similarity search.
- Hybrid retrieval using semantic and keyword search.
- RAG-based question answering.
- Page-level inline citations.
- Answer grounding validation.
- Citation reference validation.
- Follow-up question support using conversation memory.
- Document listing and deletion.
- Duplicate document detection.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| AI model | OpenAI API |
| Embeddings | text-embedding-3-small |
| Vector database | FAISS |
| PDF processing | pypdf |
| API documentation | Swagger / OpenAPI |
| Version control | Git and GitHub |

## Project Structure

```text
ai-knowledge-agent/
│
├── app/
│   ├── api/
│   │   └── routes.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── services/
│   │   ├── ai_service.py
│   │   ├── chunking_service.py
│   │   ├── document_service.py
│   │   ├── memory_service.py
│   │   └── vector_store.py
│   │
│   └── main.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/racreyu18/AI-agent-RAG.git
cd AI-agent-RAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=your_configured_openai_model
```

Never commit your `.env` file or expose your API key.

### 5. Start the application

```bash
python -m uvicorn app.main:app --reload
```

## API Documentation

Once the application is running, open:

- Swagger UI: http://127.0.0.1:8000/docs
- API health check: http://127.0.0.1:8000/health

## How It Works

1. Upload a PDF document.
2. Extract text and split it into manageable chunks.
3. Generate embeddings using OpenAI.
4. Store document embeddings in FAISS.
5. Retrieve relevant content using hybrid search.
6. Generate an answer using the retrieved context.
7. Validate the answer and its citations.
8. Return the answer with source and page references.

## Current Limitations

- Conversation memory is currently stored in application memory.
- Production deployment requires durable storage for uploaded documents and the FAISS index.
- An OpenAI API key is required to use AI and embedding features.

## Future Improvements

- Persistent conversation memory.
- Production deployment.
- User authentication and document access control.
- Improved document storage.
- Automated testing and CI/CD.

## Author

Developed as a hands-on AI engineering project using Python, FastAPI, OpenAI and FAISS.
