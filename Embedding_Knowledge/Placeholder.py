import os, re, openai, time, json
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ✅ Load environment variables and API keys
load_dotenv("Keys.env")

# ✅ Secure API Keys
openai.api_key = os.getenv("OPENAI_API_KEY")
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))


def clean_text(text):
    """Cleans up text by removing unnecessary new lines and extra spaces."""
    text = re.sub(r"\n+", " ", text)  # Convert all new lines into spaces
    text = re.sub(r"\s+", " ", text)  # Remove extra spaces
    return text.strip()

def chunk_text(text, chunk_size=800, chunk_overlap=100):
    """Splits cleaned text into smaller chunks to fit within OpenAI's limits."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return text_splitter.split_text(text)

# ✅ Read and Clean the Text
file_path = "Input.txt"
output_file = "output_chunks.txt"

try:
    with open(file_path, "r", encoding="utf-8", errors= "replace") as f:
        raw_text = f.read()
except FileNotFoundError:
    print(f"❌ ERROR: File '{file_path}' not found.")
    exit()


cleaned_text = clean_text(raw_text)
chunks = chunk_text(cleaned_text)

# ✅ Save Cleaned Chunks to a File (One Line Per Chunk)
try:
    with open(output_file, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(f"Chunk {i+1}: {chunk.strip()}\n---\n")  # Clear separator
except IOError as e:
    print(f"❌ ERROR: Could not write to file. {e}")
    exit()

# ✅ Print Summary
print(f"✅ Successfully saved {len(chunks)} chunks to '{output_file}'")





#Embed the text in the chunks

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
