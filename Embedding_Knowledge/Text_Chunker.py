import os
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter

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

try:
    with open(output_file, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(f"Chunk {i+1}: {chunk.strip()}\n---\n")  # Clear separator
except IOError as e:
    print(f"❌ ERROR: Could not write to file. {e}")
    exit()

print(f"✅ Successfully saved {len(chunks)} chunks to '{output_file}'")
