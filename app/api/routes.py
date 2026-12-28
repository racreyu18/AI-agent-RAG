
from app.services.vector_store import VectorStore
from app.services.memory_service import conversation_memory

from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel, Field, field_validator

from app.services.document_service import extract_pages_from_pdf

from app.services.ai_service import (
    generate_answer,
    generate_embeddings,
    generate_query_embedding,
    generate_rag_answer,
    rewrite_followup_question,
    validate_answer_grounding,
    validate_inline_citations
)

from app.services.chunking_service import split_pages_into_chunks

import tempfile
import os
import hashlib


# Create API router
router = APIRouter()


# Initialize FAISS vector database
vector_store = VectorStore(dimension=1536)
vector_store.load()


# Request model
class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        description="Question for the AI assistant"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Question cannot be empty or contain only spaces"
            )

        return value


# Hybrid retrieval using semantic search and keyword search
def retrieve_document_results(
    query_embedding: list[float],
    query_text: str,
    document_id: str | None = None,
    top_k: int = 5
):

    if vector_store.index.ntotal == 0:
        return []

    if document_id and not vector_store.document_exists(document_id):

        raise HTTPException(
            status_code=404,
            detail="Selected document not found."
        )

    results = vector_store.hybrid_search(
        query_embedding=query_embedding,
        query_text=query_text,
        top_k=top_k,
        max_per_document=5,
        document_id=document_id
    )

    return results


# Home endpoint
@router.get("/")
def home():

    return {
        "message": "Welcome to AI Knowledge Agent!",
        "status": "Application is running"
    }


# Health endpoint
@router.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# Normal AI chat
@router.post("/chat")
def chat(request: ChatRequest):

    try:

        answer = generate_answer(request.question)

        return {
            "question": request.question,
            "answer": answer
        }

    except RuntimeError as error:

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


# Hybrid search with optional document filtering
@router.post("/search")
def search_document(
    request: ChatRequest,
    document_id: str | None = None
):

    try:

        query_embedding = generate_query_embedding(
            request.question
        )

        if vector_store.index.ntotal == 0:

            raise HTTPException(
                status_code=404,
                detail="No documents found. Upload a PDF first."
            )

        results = retrieve_document_results(
            query_embedding=query_embedding,
            query_text=request.question,
            document_id=document_id,
            top_k=5
        )

        if not results:

            raise HTTPException(
                status_code=404,
                detail="No relevant results found in the selected documents."
            )

        return {
            "question": request.question,
            "document_id": document_id,
            "retrieval_method": "hybrid_rrf",
            "total_results": len(results),
            "results": results
        }

    except RuntimeError as error:

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


# List uploaded documents
@router.get("/documents")
def get_documents():

    documents = vector_store.list_documents()

    return {
        "total_documents": len(documents),
        "documents": documents
    }


# Delete uploaded document
@router.delete("/documents/{document_id}")
def delete_document(document_id: str):

    deleted = vector_store.delete_document(document_id)

    if not deleted:

        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    vector_store.save()

    return {
        "message": "Document deleted successfully.",
        "document_id": document_id,
        "remaining_vectors": vector_store.index.ntotal
    }


# PDF upload with page-level metadata and re-indexing
@router.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    temp_path = None

    try:

        # Read uploaded PDF
        file_content = await file.read()

        if not file_content:

            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty."
            )

        # Generate document ID
        document_id = hashlib.sha256(file_content).hexdigest()

        is_reindex = vector_store.document_exists(document_id)

        # Save PDF temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(file_content)
            temp_path = temp_file.name

        # Extract pages
        pages = extract_pages_from_pdf(temp_path)

        if not pages:

            raise HTTPException(
                status_code=400,
                detail="No readable text found in PDF."
            )

        # Split pages into chunks
        chunk_records = split_pages_into_chunks(
            pages,
            chunk_size=500,
            overlap=50
        )

        if not chunk_records:

            raise HTTPException(
                status_code=400,
                detail="No text chunks could be generated."
            )

        chunks = [
            record["text"] for record in chunk_records
        ]

        page_numbers = [
            record["page_number"] for record in chunk_records
        ]

        # Generate embeddings
        embeddings = generate_embeddings(chunks)

        if not embeddings:

            raise HTTPException(
                status_code=502,
                detail="Failed to generate document embeddings."
            )

        if len(embeddings) != len(chunks):

            raise HTTPException(
                status_code=502,
                detail="Embedding count does not match chunk count."
            )

        # Replace existing document after successful embedding generation
        if is_reindex:

            deleted = vector_store.delete_document(document_id)

            if not deleted:

                raise HTTPException(
                    status_code=500,
                    detail="Could not replace the existing document."
                )

        # Store embeddings and page metadata
        vector_store.add_embeddings(
            embeddings=embeddings,
            chunks=chunks,
            document_id=document_id,
            filename=file.filename,
            page_numbers=page_numbers
        )

        vector_store.save()

        message = (
            "PDF re-indexed successfully with page metadata."
            if is_reindex
            else "PDF uploaded successfully with page metadata."
        )

        return {
            "filename": file.filename,
            "document_id": document_id,
            "message": message,
            "reindexed": is_reindex,
            "total_pages": len(pages),
            "total_chunks": len(chunks),
            "total_embeddings": len(embeddings),
            "vector_dimensions": len(embeddings[0]),
            "total_vectors_stored": vector_store.index.ntotal
        }

    except RuntimeError as error:

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# RAG question answering with memory, hybrid retrieval,
# grounding validation and precise inline citations
@router.post("/ask")
def ask_question(
    request: ChatRequest,
    session_id: str = "default",
    document_id: str | None = None
):

    try:

        # Step 1: Get conversation history
        conversation_history = conversation_memory.get_history(
            session_id
        )

        # Step 2: Rewrite follow-up question
        search_question = rewrite_followup_question(
            request.question,
            conversation_history
        )

        # Step 3: Generate embedding
        query_embedding = generate_query_embedding(
            search_question
        )

        # Step 4: Perform hybrid search
        results = retrieve_document_results(
            query_embedding=query_embedding,
            query_text=search_question,
            document_id=document_id,
            top_k=5
        )

        retrieval_method = "rewritten_question_hybrid"

        # Step 5: Fallback to original question if needed
        if not results and search_question.strip() != request.question.strip():

            original_embedding = generate_query_embedding(
                request.question
            )

            results = retrieve_document_results(
                query_embedding=original_embedding,
                query_text=request.question,
                document_id=document_id,
                top_k=5
            )

            retrieval_method = "original_question_fallback_hybrid"

        # Step 6: Check retrieval results
        if not results:

            raise HTTPException(
                status_code=404,
                detail=(
                    "No relevant documents found. "
                    "Try rephrasing your question or check the selected document."
                )
            )

        # Step 7: Create unique page sources and citation IDs
        seen_sources = {}

        for result in results:

            source_key = (
                result["document_id"],
                result.get("page_number")
            )

            if source_key not in seen_sources:

                citation_id = f"C{len(seen_sources) + 1}"

                seen_sources[source_key] = {
                    "citation_id": citation_id,
                    "document_id": result["document_id"],
                    "filename": result["filename"],
                    "page_number": result.get("page_number"),
                    "semantic_score": result.get("semantic_score", 0.0),
                    "keyword_score": result.get("keyword_score", 0.0),
                    "hybrid_score": result.get("hybrid_score", 0.0)
                }

            else:

                source = seen_sources[source_key]

                if result.get("hybrid_score", 0.0) > source["hybrid_score"]:

                    source["semantic_score"] = result.get(
                        "semantic_score", 0.0
                    )

                    source["keyword_score"] = result.get(
                        "keyword_score", 0.0
                    )

                    source["hybrid_score"] = result.get(
                        "hybrid_score", 0.0
                    )

        # Step 8: Build context with precise page citation IDs
        context_parts = []

        for result in results:

            source_key = (
                result["document_id"],
                result.get("page_number")
            )

            source = seen_sources[source_key]

            context_parts.append(
                f"[{source['citation_id']}]\n"
                f"Source: {source['filename']}\n"
                f"Page: {source['page_number']}\n"
                f"Document content:\n{result['text']}"
            )

        context = "\n\n".join(context_parts)

        # Step 9: Generate answer with inline citations
        answer = generate_rag_answer(
            request.question,
            context,
            conversation_history
        )

        # Step 10: Validate factual grounding
        grounding_validation = validate_answer_grounding(
            request.question,
            context,
            answer
        )

        # Step 11: Validate citation references
        citation_validation = validate_inline_citations(
            answer,
            context
        )

        # Step 12: Combine validation results
        answer_supported = (
            grounding_validation["is_supported"]
            and citation_validation["is_valid"]
        )

        # Replace answer if validation fails
        if not answer_supported:

            answer = (
                "I could not verify the answer and its citations "
                "sufficiently against the retrieved document pages. "
                "Please try rephrasing your question."
            )

        # Step 13: Save conversation
        conversation_memory.add_message(
            session_id,
            "user",
            request.question
        )

        conversation_memory.add_message(
            session_id,
            "assistant",
            answer
        )

        # Step 14: Prepare structured citations
        citations = []

        for source in seen_sources.values():

            citations.append({
                "citation_id": source["citation_id"],
                "document_id": source["document_id"],
                "filename": source["filename"],
                "page_number": source["page_number"]
            })

        # Step 15: Return response
        return {
            "session_id": session_id,
            "document_id": document_id,
            "question": request.question,
            "search_question": search_question,
            "retrieval_method": retrieval_method,
            "answer": answer,

            "grounding_validation": {
                "is_supported": grounding_validation["is_supported"],
                "evaluation": grounding_validation["evaluation"]
            },

            "citation_validation": citation_validation,

            "answer_validation_passed": answer_supported,

            "total_results": len(results),
            "citations": citations,
            "sources": list(seen_sources.values())
        }

    except RuntimeError as error:

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


# Clear conversation history
@router.delete("/memory/{session_id}")
def clear_conversation(session_id: str):

    conversation_memory.clear_history(session_id)

    return {
        "message": "Conversation history cleared successfully.",
        "session_id": session_id
    }
