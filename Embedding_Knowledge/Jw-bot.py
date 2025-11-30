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
    response = openai.Embedding.create(input=text, model=model)
    return response['data'][0]['embedding']

# ✅ Search Pinecone
def search_pinecone(query, top_k=10, threshold=0.7):
    """Search Pinecone and return relevant chunks."""
    try:
        query_embedding = get_embedding(query)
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
    prompt = f"Compare these two texts and identify any contradictions:\n\nText 1:\n{text1}\n\nText 2:\n{text2}\n\nExplain the differences and contradictions."
    
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response['choices'][0]['message']['content']

# ✅ Chat Function
def chat_with_bot(user_query):
    """Retrieve data, analyze, and generate a GPT response."""
    
    # 🔍 Step 1: Retrieve relevant chunks
    relevant_chunks = search_pinecone(user_query)

    if not relevant_chunks:
        return "I couldn't find relevant information in the database. Can you ask differently?"

    # 🔥 Step 2: Prepare Context
    context = truncate_context("\n\n".join(relevant_chunks))

    # 🔄 Step 3: Chat History Integration
    chat_history.append({"role": "user", "content": user_query})

    messages = [
        {"role": "system", "content": "You are an AI assistant trained in analyzing religious and historical texts. Provide critical analysis, comparisons, and insights based on retrieved documents."}
    ] + chat_history[-5:] + [
        {"role": "user", "content": f"Using this information:\n{context}\n\nAnswer: {user_query}"}
    ]

    # 🚀 Step 4: Stream Response from GPT-4
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=messages,
        stream=True  # Enable streaming for smoother output
    )

    bot_reply = ""
    for chunk in response:
        if "choices" in chunk and chunk["choices"]:
            bot_reply += chunk["choices"][0]["delta"].get("content", "")
            print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)

    chat_history.append({"role": "assistant", "content": bot_reply})

    return bot_reply

# ✅ Main Loop
if __name__ == "__main__":
    while True:
        user_input = input("\nAsk a question (or type 'exit' to quit): ")
        if user_input.lower() == "exit":
            break
        elif "compare:" in user_input:  # Compare documents mode
            _, text1, text2 = user_input.split("compare:", 2)
            print("\n🤖 Bot: " + compare_versions(text1.strip(), text2.strip()))
        else:
            print("\n🤖 Bot: ", end="")
            chat_with_bot(user_input)
