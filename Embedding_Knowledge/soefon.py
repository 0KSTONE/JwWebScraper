import os
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# ✅ Load the Sentence Transformer model


# 📌 Step 1: Clean the Text
def clean_text(text):
    """Cleans up text by removing all new lines while keeping paragraph structure."""
    text = re.sub(r"\n+", " ", text)  # Convert all new lines into spaces
    text = re.sub(r"\s+", " ", text)  # Remove extra spaces
    return text.strip()

# 📌 Step 2: Chunk the Text
def chunk_text(text, chunk_size=500, chunk_overlap=100):
    """Splits cleaned text into smaller chunks for vectorization."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return text_splitter.split_text(text)

# 📌 Step 3: Convert Chunks to Embeddings


# 📂 Step 4: Read and Clean Text from File
input_file = "Input.txt"  # Replace with your input file path
output_file = "output_chunks2.txt"


try:
    with open(input_file, "r", encoding="utf-8", errors= "replace") as f:
        raw_text = f.read()
except FileNotFoundError:
    print(f"❌ ERROR: File '{input_file}' not found. Make sure the file exists.")
    exit()

# 📌 Step 5: Process Text
cleaned_text = clean_text(raw_text)
chunks = chunk_text(cleaned_text)

# 📌 Step 6: Convert Chunks to Embeddings


# 📂 Step 7: Save Cleaned Chunks to a File (One Line Per Chunk)
with open(output_file, "w", encoding="utf-8") as f:
    for i, chunk in enumerate(chunks):
        f.write(f"Chunk {i+1}: {chunk} | ")

# 📂 Step 8: Save Embeddings to a File (One Line Per Embedding)


# ✅ Step 9: Print Summary
print(f"✅ Successfully cleaned and processed '{input_file}'")
print(f"🔹 Total Chunks: {len(chunks)}")
print(f"📂 Chunks saved to '{output_file}' (Single Line Output)")
print(f"🔹 First chunk: {chunks[0]}")

