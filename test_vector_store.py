
from app.services.vector_store import VectorStore

# Create vector database
store = VectorStore(dimension=1536)

# Sample document chunks
chunks = [
    "Python is a programming language.",
    "Docker is used for containerization.",
    "FastAPI is a Python web framework."
]

# Generate sample embeddings for testing
import numpy as np

embeddings = np.random.rand(3, 1536).astype(np.float32).tolist()

# Add embeddings to FAISS
store.add_embeddings(embeddings, chunks)

print("Total vectors:", store.index.ntotal)

# Search using one of the existing embeddings
results = store.search(embeddings[0], top_k=2)

print("\nSearch results:")

for result in results:
    print("Score:", result["score"])
    print("Text:", result["text"])
