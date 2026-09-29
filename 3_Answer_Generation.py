from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


persistent_directory = "db/chroma_db"


# Load embeddings and vector store
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)


# Search for relevant documents
query = "How much did Microsoft pay to acquire GitHub?"

retriever = db.as_retriever(search_kwargs={"k": 5})

# You can alternatively use a similarity score threshold:
#
# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 5,
#         "score_threshold": 0.3
#     }
# )


# Retrieve relevant documents
relevant_docs = retriever.invoke(query)


print(f"User Query: {query}")


# Display retrieved context
print("--- Context ---")

for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")


# Combine the query and relevant document contents
combined_input = f"""
Based on the following documents, please answer this question:

Question:
{query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Please provide a clear and helpful answer using ONLY the
information from these documents.

Do not use your own knowledge.
Do not guess or make up information.

If you cannot find the answer in the documents, say:

"I don't have enough information to answer that question
based on the provided documents."
"""


# Create a local Qwen model through Ollama
model = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)


# Define messages for the model
messages = [
    SystemMessage(
        content="You are a helpful assistant that answers questions "
                "using only the provided documents."
    ),
    HumanMessage(content=combined_input),
]


# Generate answer
result = model.invoke(messages)


# Display generated response
print("\n--- Generated Response ---")
print("Content only:")
print(result.content)