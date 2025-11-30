import openai
import os
import logging
import tiktoken
from dotenv import load_dotenv
from pinecone import Pinecone

# ✅ Load environment variables
load_dotenv("Keys.env")

# ✅ Secure API Keys
openai.api_key = os.getenv("OPENAI_API_KEY")
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# ✅ Initialize Pinecone Index
index_name = "jw-watchtower"
index = pc.Index(index_name)

# ✅ Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ✅ Chat Memory (Last 5 Exchanges)
chat_history = []

# ✅ Generate Embeddings
def get_embedding(text, model="text-embedding-ada-002"):
    """Generate an embedding for a given text."""
    try:
        response = openai.Embedding.create(input=text, model=model)
        return response['data'][0]['embedding']
    except Exception as e:
        logging.error(f"Error generating embedding: {e}")
        return None

# ✅ Search Pinecone
def search_pinecone(query, top_k=7, threshold=0.7):
    """Search Pinecone and return relevant chunks."""
    try:
        query_embedding = get_embedding(query)
        if query_embedding is None:
            return []

        results = index.query(vector=query_embedding, top_k=top_k, include_metadata=True)

        # Extract and filter results based on relevance threshold
        matches = [match for match in results['matches'] if match['score'] > threshold]
        logging.info(f"Found {len(matches)} relevant results for query: {query}")
        
        return [match['metadata']['text'] for match in matches if 'text' in match['metadata']]
    except Exception as e:
        logging.error(f"Error querying Pinecone: {e}")
        return []

# ✅ Truncate Context to Fit Token Limit
def truncate_context(text, max_tokens=1500):
    """Ensure the retrieved text doesn't exceed GPT-4's token limits."""
    enc = tiktoken.encoding_for_model("gpt-4")
    tokens = enc.encode(text)
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    return enc.decode(tokens)

# ✅ Compare Two Document Versions
def compare_versions(text1, text2):
    """Compare two texts and highlight contradictions."""
    prompt = f"""
    Compare these two texts and identify any contradictions or differences:
    
    --- Text 1 ---
    {text1}
    
    --- Text 2 ---
    {text2}
    
    Provide a clear explanation of any differences found.
    """

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[{"role": "system", "content": "You are an expert in text analysis and comparison."},
                      {"role": "user", "content": prompt}]
        )
        return response['choices'][0]['message']['content']
    except Exception as e:
        logging.error(f"Error comparing texts: {e}")
        return "❌ Error: Unable to compare texts."

# ✅ Compare Retrieved Data with Real-World Information
def compare_with_real_life(user_input):
    """Retrieves information from Pinecone and compares it to real-world knowledge using GPT-4."""
    
    # Step 1: Retrieve Relevant Chunks from Pinecone
    relevant_chunks = search_pinecone(user_input)
    
    if not relevant_chunks:
        return "❌ No relevant information found in the database."

    # Step 2: Construct a Prompt for GPT-4
    context = truncate_context("\n\n".join(relevant_chunks))
    
    prompt = f"""
    The following information was retrieved from a private knowledge database:
    
    {context}
    
    Compare this information with real-world knowledge as of today.
    Highlight any discrepancies or confirm its accuracy. Provide sources if possible.
    
    User Question: {user_input}
    """

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a fact-checking AI that compares private data with real-world knowledge."},
                {"role": "user", "content": prompt}
            ]
        )
        return response['choices'][0]['message']['content']
    except Exception as e:
        logging.error(f"Error fetching GPT-4 response: {e}")
        return "❌ Error: Unable to compare with real-world knowledge."

# ✅ Main Chatbot Loop
if __name__ == "__main__":
    while True:
        user_input = input("\nAsk a question (or type 'exit' to quit): ")
        if user_input.lower() == "exit":
            break
        elif user_input.startswith("compare:"):  # Compare documents mode
            try:
                _, text1, text2 = user_input.split("compare:", 2)
                print("\n🤖 Bot: " + compare_versions(text1.strip(), text2.strip()))
            except ValueError:
                print("\n❌ Error: Please provide two texts to compare in the format 'compare: Text1 | Text2'")
        else:
            print("\n🤖 Bot: " + compare_with_real_life(user_input))
