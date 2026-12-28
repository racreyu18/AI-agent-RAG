
import pickle
import faiss
import numpy as np
import os
import re
from collections import Counter
from datetime import datetime, timezone


class VectorStore:

    def __init__(self, dimension: int = 1536):

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)

        self.chunks = []
        self.document_ids = []
        self.page_numbers = []
        self.documents = {}

    # Add embeddings to FAISS
    def add_embeddings(
        self,
        embeddings: list[list[float]],
        chunks: list[str],
        document_id: str = "unknown",
        filename: str = "unknown",
        page_numbers: list[int] | None = None
    ):

        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks count must match")

        if not embeddings:
            return

        if page_numbers is None:
            page_numbers = [None] * len(chunks)

        if len(page_numbers) != len(chunks):
            raise ValueError("Page numbers and chunks count must match")

        vectors = np.array(embeddings, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError("Embedding dimensions do not match FAISS index")

        faiss.normalize_L2(vectors)
        self.index.add(vectors)

        self.chunks.extend(chunks)
        self.document_ids.extend([document_id] * len(chunks))
        self.page_numbers.extend(page_numbers)

        self.documents[document_id] = {
            "document_id": document_id,
            "filename": filename,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "total_chunks": len(chunks)
        }

    # Format a search result
    def _format_result(self, score: float, idx: int):

        document_id = self.document_ids[idx]
        metadata = self.documents.get(document_id, {})

        return {
            "document_id": document_id,
            "filename": metadata.get("filename", "Unknown"),
            "page_number": self.page_numbers[idx],
            "text": self.chunks[idx],
            "score": float(score)
        }

    # Tokenize text for keyword search
    @staticmethod
    def _tokenize(text: str) -> list[str]:

        return re.findall(r"[a-zA-Z0-9@.+#_-]+", text.lower())

    # Semantic search using FAISS
    def search(self, query_embedding: list[float], top_k: int = 3):

        if self.index.ntotal == 0:
            return []

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_vector = np.array(
            [query_embedding],
            dtype=np.float32
        )

        if query_vector.shape[1] != self.dimension:
            raise ValueError("Query embedding dimensions do not match")

        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append(
                self._format_result(float(score), int(idx))
            )

        return results

    # Keyword search
    def keyword_search(
        self,
        query_text: str,
        top_k: int = 10,
        document_id: str | None = None
    ):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_tokens = self._tokenize(query_text)

        if not query_tokens:
            return []

        query_terms = set(query_tokens)
        results = []

        for idx, chunk in enumerate(self.chunks):

            if document_id and self.document_ids[idx] != document_id:
                continue

            chunk_tokens = self._tokenize(chunk)
            chunk_counts = Counter(chunk_tokens)

            matched_terms = query_terms.intersection(chunk_counts)

            if not matched_terms:
                continue

            # Reward matching terms and repeated occurrences
            matched_count = sum(
                min(chunk_counts[term], 3)
                for term in matched_terms
            )

            score = matched_count / max(len(query_terms), 1)

            result = self._format_result(score, idx)
            result["keyword_score"] = float(score)

            results.append(result)

        results.sort(
            key=lambda item: item["keyword_score"],
            reverse=True
        )

        return results[:top_k]

    # Hybrid search: combine semantic and keyword search
    def hybrid_search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 10,
        max_per_document: int = 5,
        document_id: str | None = None
    ):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if max_per_document <= 0:
            raise ValueError("max_per_document must be positive")

        if document_id and not self.document_exists(document_id):
            return []

        # Retrieve semantic results
        semantic_results = self.search(
            query_embedding,
            top_k=self.index.ntotal
        )

        if document_id:
            semantic_results = [
                result for result in semantic_results
                if result["document_id"] == document_id
            ]

        # Retrieve keyword results
        keyword_results = self.keyword_search(
            query_text,
            top_k=self.index.ntotal,
            document_id=document_id
        )

        # Store results using their chunk index
        combined = {}

        # Semantic contribution
        for rank, result in enumerate(semantic_results, start=1):

            key = (
                result["document_id"],
                result["page_number"],
                result["text"]
            )

            combined[key] = {
                **result,
                "semantic_score": result["score"],
                "keyword_score": 0.0,
                "semantic_rank": rank,
                "keyword_rank": None
            }

        # Keyword contribution
        for rank, result in enumerate(keyword_results, start=1):

            key = (
                result["document_id"],
                result["page_number"],
                result["text"]
            )

            if key not in combined:

                combined[key] = {
                    **result,
                    "semantic_score": 0.0,
                    "keyword_score": result["keyword_score"],
                    "semantic_rank": None,
                    "keyword_rank": rank
                }

            else:

                combined[key]["keyword_score"] = result["keyword_score"]
                combined[key]["keyword_rank"] = rank

        # Reciprocal Rank Fusion
        for result in combined.values():

            semantic_rank = result["semantic_rank"]
            keyword_rank = result["keyword_rank"]

            semantic_contribution = (
                1 / (60 + semantic_rank)
                if semantic_rank is not None else 0
            )

            keyword_contribution = (
                1 / (60 + keyword_rank)
                if keyword_rank is not None else 0
            )

            result["hybrid_score"] = (
                semantic_contribution + keyword_contribution
            )

        # Sort by combined score
        ranked_results = sorted(
            combined.values(),
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        # Balance results across documents
        grouped_results = {}

        for result in ranked_results:

            current_id = result["document_id"]

            grouped_results.setdefault(current_id, []).append(result)

        balanced_results = []
        position = 0
        document_groups = list(grouped_results.values())

        while len(balanced_results) < top_k:

            added_result = False

            for group in document_groups:

                if position < min(len(group), max_per_document):

                    balanced_results.append(group[position])
                    added_result = True

                    if len(balanced_results) >= top_k:
                        break

            if not added_result:
                break

            position += 1

        return balanced_results

    # Balanced semantic search across documents
    def search_across_documents(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        max_per_document: int = 5,
        document_id: str | None = None
    ):

        if self.index.ntotal == 0:
            return []

        if top_k <= 0 or max_per_document <= 0:
            raise ValueError("Search limits must be positive")

        if document_id and not self.document_exists(document_id):
            return []

        all_results = self.search(
            query_embedding,
            top_k=self.index.ntotal
        )

        if document_id:
            all_results = [
                result for result in all_results
                if result["document_id"] == document_id
            ]

        grouped_results = {}

        for result in all_results:

            current_id = result["document_id"]
            grouped_results.setdefault(current_id, []).append(result)

        for group in grouped_results.values():
            group.sort(
                key=lambda item: item["score"],
                reverse=True
            )

        document_groups = [
            group[:max_per_document]
            for group in grouped_results.values()
        ]

        balanced_results = []
        position = 0

        while len(balanced_results) < top_k:

            added_result = False

            for group in document_groups:

                if position < len(group):

                    balanced_results.append(group[position])
                    added_result = True

                    if len(balanced_results) >= top_k:
                        break

            if not added_result:
                break

            position += 1

        return balanced_results

    # Save vector database
    def save(self, directory: str = "vector_db"):

        os.makedirs(directory, exist_ok=True)

        faiss.write_index(
            self.index,
            os.path.join(directory, "index.faiss")
        )

        with open(os.path.join(directory, "chunks.pkl"), "wb") as file:
            pickle.dump(self.chunks, file)

        with open(os.path.join(directory, "document_ids.pkl"), "wb") as file:
            pickle.dump(self.document_ids, file)

        with open(os.path.join(directory, "page_numbers.pkl"), "wb") as file:
            pickle.dump(self.page_numbers, file)

        with open(os.path.join(directory, "documents.pkl"), "wb") as file:
            pickle.dump(self.documents, file)

        print("Vector database saved successfully.")

    # Load vector database
    def load(self, directory: str = "vector_db"):

        index_path = os.path.join(directory, "index.faiss")
        chunks_path = os.path.join(directory, "chunks.pkl")
        document_ids_path = os.path.join(directory, "document_ids.pkl")
        page_numbers_path = os.path.join(directory, "page_numbers.pkl")
        documents_path = os.path.join(directory, "documents.pkl")

        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            print("No saved vector database found.")
            return

        self.index = faiss.read_index(index_path)

        with open(chunks_path, "rb") as file:
            self.chunks = pickle.load(file)

        if os.path.exists(document_ids_path):
            with open(document_ids_path, "rb") as file:
                self.document_ids = pickle.load(file)
        else:
            self.document_ids = ["unknown"] * len(self.chunks)

        if os.path.exists(page_numbers_path):
            with open(page_numbers_path, "rb") as file:
                self.page_numbers = pickle.load(file)
        else:
            self.page_numbers = [None] * len(self.chunks)

        if os.path.exists(documents_path):
            with open(documents_path, "rb") as file:
                self.documents = pickle.load(file)
        else:
            self.documents = {}

            for current_id in set(self.document_ids):
                self.documents[current_id] = {
                    "document_id": current_id,
                    "filename": "Unknown",
                    "uploaded_at": "Unknown",
                    "total_chunks": self.document_ids.count(current_id)
                }

        if len(self.chunks) != len(self.document_ids):
            raise ValueError("Stored chunks and document IDs do not match")

        if len(self.chunks) != len(self.page_numbers):
            raise ValueError("Stored chunks and page numbers do not match")

        if self.index.ntotal != len(self.chunks):
            raise ValueError("FAISS index and stored chunks do not match")

        print("Vector database loaded successfully.")

    # Check whether a document exists
    def document_exists(self, document_id: str) -> bool:

        return (
            document_id in self.documents
            or document_id in self.document_ids
        )

    # List stored documents
    def list_documents(self):

        return [
            {
                "document_id": document_id,
                "filename": metadata.get("filename", "Unknown"),
                "uploaded_at": metadata.get("uploaded_at", "Unknown"),
                "total_chunks": metadata.get("total_chunks", 0)
            }
            for document_id, metadata in self.documents.items()
        ]

    # Delete a document and rebuild FAISS index
    def delete_document(self, document_id: str) -> bool:

        if not self.document_exists(document_id):
            return False

        old_vectors = self.index.reconstruct_n(
            0,
            self.index.ntotal
        )

        remaining_vectors = []
        remaining_chunks = []
        remaining_document_ids = []
        remaining_page_numbers = []

        for i, current_id in enumerate(self.document_ids):

            if current_id != document_id:

                remaining_vectors.append(old_vectors[i])
                remaining_chunks.append(self.chunks[i])
                remaining_document_ids.append(current_id)
                remaining_page_numbers.append(self.page_numbers[i])

        self.index = faiss.IndexFlatIP(self.dimension)

        if remaining_vectors:

            vectors = np.array(
                remaining_vectors,
                dtype=np.float32
            )

            self.index.add(vectors)

        self.chunks = remaining_chunks
        self.document_ids = remaining_document_ids
        self.page_numbers = remaining_page_numbers

        self.documents.pop(document_id, None)

        return True
