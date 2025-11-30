import openai
from pinecone import Pinecone
from Embedding_Knowledge.Keys import OPENAI_API_KEY, PINECONE_API_KEY

# ✅ Initialize OpenAI API
openai.api_key = OPENAI_API_KEY

# ✅ Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY, environment="us-east1-gcp")

# ✅ Connect to Pinecone index
index_name = "jw-watchtower"
index = pc.Index(index_name)

# ✅ Function to generate embeddings using OpenAI
def get_embedding(text, model="text-embedding-ada-002"):
    """Generate an embedding for a given text."""
    response = openai.Embedding.create(input=text, model=model)
    return response['data'][0]['embedding']

# ✅ Function to search Pinecone for relevant text
def search_pinecone(query, top_k=10):
    """Search Pinecone index and return the most relevant chunks."""
    query_embedding = get_embedding(query)
    results = index.query(vector=query_embedding, top_k=top_k, include_metadata=True)
    
    # Extract the original text from metadata
    return [match['metadata']['text'] for match in results['matches'] if 'text' in match['metadata']]

# ✅ Function to generate an AI response based on retrieved text
def chat_with_bot(user_query):
    """Fetch relevant data from Pinecone and generate a GPT-4 response."""
    
    # Step 1: Retrieve relevant chunks
    relevant_chunks = search_pinecone(user_query)

    if not relevant_chunks:
        return "I couldn't find relevant information in the database. Can you ask differently?"

    # Step 2: Construct context for GPT
    context = "\n\n".join(relevant_chunks)

    # Step 3: Construct final prompt for GPT-4
    prompt = f"Use the following retrieved information to answer the question:\n\n{context}\n\nQuestion: {user_query}\nAnswer:"

    # Step 4: Get response from GPT-4
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are an assistant that provides accurate answers using the retrieved information."},
            {"role": "user", "content": prompt}
        ]
    )

    return response['choices'][0]['message']['content']


# ✅ Example Usage
if __name__ == "__main__":
    while True:
        user_input = input("\nAsk a question (or type 'exit' to quit): ")
        if user_input.lower() == "exit":
            break
        answer = chat_with_bot(user_input)
        print(f"\n🤖 Bot: {answer}")
