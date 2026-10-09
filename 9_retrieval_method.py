from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

# ──────────────────────────────────────────────────────────────────
# SETUP
# ──────────────────────────────────────────────────────────────────

persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# ──────────────────────────────────────────────────────────────────
# QUERY TO TEST
# ──────────────────────────────────────────────────────────────────

query = "What are the two main components of the Transformer architecture?"

# Another query you can try:
# query = "How many attention heads does the Transformer use?"

print(f"Query: {query}\n")


# ──────────────────────────────────────────────────────────────────
# METHOD 1: BASIC SIMILARITY SEARCH
# Returns the top k most similar documents
# ──────────────────────────────────────────────────────────────────

# print("=== METHOD 1: Similarity Search (k=3) ===")

# retriever = db.as_retriever(
#     search_kwargs={"k": 3}
# )

# docs = retriever.invoke(query)

# print(f"Retrieved {len(docs)} documents:\n")

# for i, doc in enumerate(docs, 1):
#     print(f"Document {i}:")
#     print(f"{doc.page_content}\n")

# print("-" * 60)

# print("Database path:", persistent_directory)
# print("Collection name:", db._collection.name)
# print("Total documents:", db._collection.count())

# ──────────────────────────────────────────────────────────────────
# METHOD 2: SIMILARITY WITH SCORE THRESHOLD
# ──────────────────────────────────────────────────────────────────

# print("\n=== METHOD 2: Similarity with Score Threshold ===")

# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 3,
#         "score_threshold": 0.3
#     }
# )

# docs = retriever.invoke(query)

# print(f"Retrieved {len(docs)} documents:\n")

# for i, doc in enumerate(docs, 1):
#     print(f"Document {i}:")
#     print(f"{doc.page_content}\n")

# print("-" * 60)


# ──────────────────────────────────────────────────────────────────
# METHOD 3: MAXIMUM MARGINAL RELEVANCE (MMR)
# Balances relevance and diversity
# ──────────────────────────────────────────────────────────────────

# print("\n=== METHOD 3: Maximum Marginal Relevance (MMR) ===")

# retriever = db.as_retriever(
#     search_type="mmr",
#     search_kwargs={
#         "k": 3,
#         "fetch_k": 10,
#         "lambda_mult": 0.5
#     }
# )

# docs = retriever.invoke(query)

# print(f"Retrieved {len(docs)} documents:\n")

# for i, doc in enumerate(docs, 1):
#     print(f"Document {i}:")
#     print(f"{doc.page_content}\n")

# print("=" * 60)

print("Done! Try different queries or parameters.")


# ──────────────────────────────────────────────────────────────────
# METHOD 4: ANSWER GENERATION USING OLLAMA
# ──────────────────────────────────────────────────────────────────

# print("\n=== METHOD 4: Answer Generation ===")

# # Initialize local LLM
# llm = ChatOllama(
#     model="qwen2.5:1.5b",
#     temperature=0
# )

# # Create context from retrieved documents
# context = "\n\n".join(
#     doc.page_content for doc in docs
# )

# # Create prompt
# prompt = f"""
# You are a helpful RAG assistant.

# Answer the question using ONLY the retrieved context.
# If the answer is not present in the context,
# say you don't have enough information.

# Context:
# {context}

# Question:
# {query}

# Answer:
# """

# # Generate answer
# response = llm.invoke(prompt)

# print("\n=== FINAL ANSWER ===")
# print(response.content)
