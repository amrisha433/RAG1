from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama


# --------------------------------------------------
# 1. ChromaDB location
# --------------------------------------------------

persistent_directory = "db/chroma_db"


# --------------------------------------------------
# 2. Load the SAME embedding model used during
#    ingestion
# --------------------------------------------------

print("\nLoading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# --------------------------------------------------
# 3. Load ChromaDB
# --------------------------------------------------

print("\nLoading ChromaDB...")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

print("ChromaDB loaded.")


# --------------------------------------------------
# 4. Create retriever
# --------------------------------------------------

retriever = db.as_retriever(
    search_kwargs={"k": 5}
)


# --------------------------------------------------
# 5. Load Qwen through Ollama
# --------------------------------------------------

print("\nLoading Qwen model...")

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

print("Qwen loaded.")


# --------------------------------------------------
# 6. Ask the user a question
# --------------------------------------------------

query = input("\nAsk your question: ")


# --------------------------------------------------
# 7. Retrieve relevant documents
# --------------------------------------------------

print("\nSearching ChromaDB...")

relevant_docs = retriever.invoke(query)


# --------------------------------------------------
# 8. Combine retrieved documents into context
# --------------------------------------------------

context = "\n\n".join(
    doc.page_content
    for doc in relevant_docs
)


# --------------------------------------------------
# 9. Create prompt for Qwen
# --------------------------------------------------

prompt = f"""
You are a precise RAG question-answering assistant.

You MUST answer using ONLY the provided context.

STRICT RULES:
- Do NOT use your prior knowledge.
- Do NOT guess.
- Do NOT combine unrelated dates.
- Carefully distinguish between "began production", "produced from",
  "ceased production", and "launched".
- When the question asks for a specific year, return the year
  explicitly associated with that event in the context.
- If multiple years appear, choose the year that directly answers
  the question.
- If the answer is not explicitly stated in the context, say:
  "I don't know based on the provided documents."

CONTEXT:
{context}

QUESTION:
{query}

Before answering, identify the exact sentence in the context
that answers the question.

Then give ONLY the final answer in one  to two sentences.

ANSWER:
"""


# --------------------------------------------------
# 10. Generate answer
# --------------------------------------------------

print("\n--- Retrieved Context ---")

for i, doc in enumerate(relevant_docs, 1):
    print(f"\nDocument {i}:")
    print(doc.page_content)

print("\n--- End Context ---")

print("\nGenerating answer...")

response = llm.invoke(prompt)


# --------------------------------------------------
# 11. Display final answer
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL ANSWER")
print("=" * 60)

print(response.content)

print("=" * 60)


# print("Retrieval pipeline started!")  # only for testing purposes

# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings


# persistent_directory = "db/chroma_db"


# # Load embeddings and vector store
# embedding_model = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# db = Chroma(
#     persist_directory=persistent_directory,
#     embedding_function=embedding_model,
#     collection_metadata={"hnsw:space": "cosine"}
# )


# # Search for relevant documents

# query = "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"


# retriever = db.as_retriever(
#     search_kwargs={"k": 5}
# )


# relevant_docs = retriever.invoke(query)


# print(f"\nUser Query: {query}")

# # Display results
# print("\n--- Context ---")

# for i, doc in enumerate(relevant_docs, 1):
#     print(f"\nDocument {i}:")
#     print(doc.page_content)
#     print()


# # Synthetic Questions:

# # 1. "What was NVIDIA's first graphics accelerator called?"
# # 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# # 3. "What was Microsoft's first hardware product release?"
# # 4. "How much did Microsoft pay to acquire GitHub?"
# # 5. "In what year did Tesla begin production of the Roadster?"
# # 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# # 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# # 8. "What was the original name of Microsoft before it became Microsoft?"