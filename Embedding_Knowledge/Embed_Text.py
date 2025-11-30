import openai
import time
import json
from Embedding_Knowledge.Keys import OPENAI_API_KEY

openai.api_key = OPENAI_API_KEY

BATCH_SIZE = 20  # Keep batch sizes small to avoid rate limits
embeddings_data = []  # List to store all processed data

# ✅ Load chunks from `output_chunks.txt`
input_file = "output_chunks.txt"
output_file = "output_embeddings.json"  # Use JSON for structured data

try:
    with open(input_file, "r", encoding="utf-8") as f:
        raw_chunks = f.read().split("---")  # Use separator to split chunks
        chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]  # Remove empty chunks
except FileNotFoundError:
    print(f"❌ ERROR: File '{input_file}' not found.")
    exit()

print(f"✅ Loaded {len(chunks)} chunks from '{input_file}'.")

def get_openai_embeddings(batch):
    """Fetch embeddings for a batch of text chunks from OpenAI."""
    try:
        response = openai.Embedding.create(
            input=batch,
            model="text-embedding-ada-002"
        )
        return [entry["embedding"] for entry in response["data"]]
    except Exception as e:
        print(f"❌ OpenAI API Error: {e}")
        return None

# ✅ Process in Batches
for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i:i + BATCH_SIZE]  # Get the current batch
    print(f"⏳ Processing batch {i//BATCH_SIZE + 1} / {len(chunks)//BATCH_SIZE + 1}...")

    embeddings = get_openai_embeddings(batch)

    if embeddings:
        for chunk_idx, (chunk, embedding) in enumerate(zip(batch, embeddings), start=i):
            entry = {
                "id": f"chunk-{chunk_idx + 1}",  # Unique ID for each chunk
                "embedding": embedding,  # Vector representation
                "text": chunk  # Original text as metadata
            }
            embeddings_data.append(entry)

        time.sleep(1)  # Prevent hitting OpenAI rate limits

# ✅ Save structured JSON output
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(embeddings_data, f, indent=4)

print(f"✅ Finished! Total embeddings: {len(embeddings_data)}")
print(f"📂 Embeddings saved to '{output_file}'")
