from transformers import AutoTokenizer

# Load the tokenizer for your model
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/sentence-t5-large")

print(f"{tokenizer.model_max_length}")



raw_text = "output_chunks2.txt"

with open(raw_text, 'r', encoding="utf-8") as file:
    raw_text = file.read()

# Tokenize the text and check its length
tokens = tokenizer.encode(raw_text, truncation=False)  # Don't truncate yet
num_tokens = len(tokens)

print(f"📏 Your text contains {num_tokens} tokens.")

# Check if it exceeds the model's limit (typically 512 for BERT models)
if num_tokens > tokenizer.model_max_length:
    print(f"⚠️ WARNING: Your text exceeds the model limit of {tokenizer.model_max_length} tokens and will be truncated.")
else:
    print("✅ Your text fits within the model's limit.")


