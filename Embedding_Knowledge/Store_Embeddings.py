import json
import time
from pinecone import Pinecone, ServerlessSpec
from Embedding_Knowledge.Keys import PINECONE_API_KEY

# ✅ Step 1: Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY, environment="us-east1-gcp")
index_name = "jw-watchtower"

# ✅ Ensure the Pinecone index exists
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1536,  # Ensure this matches your embedding size
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(name=index_name)

# ✅ Load embeddings from JSON file
file_path = "output_embeddings.json"

try:
    with open(file_path, "r", encoding="utf-8") as f:
        embeddings_data = json.load(f)
except FileNotFoundError:
    print(f"❌ ERROR: File '{file_path}' not found.")
    exit()

# ✅ Prepare data for upsert
chunk_embeddings = []
for entry in embeddings_data:
    chunk_id = entry["id"]  # Unique chunk ID
    vector = entry["embedding"]  # Embedding vector
    metadata = {"text": entry["text"]}  # Include original text for retrieval

    chunk_embeddings.append((chunk_id, vector, metadata))

print(f"✅ Prepared {len(chunk_embeddings)} embeddings for upload.")

# ✅ Upload embeddings to Pinecone in batches
BATCH_SIZE = 100
for i in range(0, len(chunk_embeddings), BATCH_SIZE):
    batch = chunk_embeddings[i:i + BATCH_SIZE]
    index.upsert(batch)
    print(f"✅ Uploaded batch {i//BATCH_SIZE + 1} of {len(chunk_embeddings)//BATCH_SIZE + 1}")

print(f"✅ Successfully uploaded {len(chunk_embeddings)} embeddings to Pinecone!")
