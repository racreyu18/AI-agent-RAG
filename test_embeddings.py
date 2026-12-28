
from app.services.ai_service import generate_embeddings

chunks = [
    "I am a Full Stack Developer with 5 years of experience.",
    "I have experience with React, Node.js and Python.",
    "I have worked with Linux server deployment and Jenkins."
]

embeddings = generate_embeddings(chunks)

print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))
print("Vector dimensions:", len(embeddings[0]))

print("\nEmbedding generation successful!")
