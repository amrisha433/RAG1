from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from pydantic import BaseModel
from typing import List
import json
import re

# ──────────────────────────────────────────────────────────────────
# SETUP
# ──────────────────────────────────────────────────────────────────

persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)

print("Documents in database:", db._collection.count())

# ──────────────────────────────────────────────────────────────────
# PYDANTIC MODEL
# ──────────────────────────────────────────────────────────────────

class QueryVariations(BaseModel):
    queries: List[str]

# ──────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────

original_query = "How does Tesla make money?"

print(f"\nOriginal Query: {original_query}\n")

# ──────────────────────────────────────────────────────────────────
# STEP 1: GENERATE QUERY VARIATIONS
# ──────────────────────────────────────────────────────────────────

prompt = f"""
Generate exactly 3 different variations of this query.
Keep the meaning the same, but approach it from different angles.

Original query: {original_query}

Return ONLY valid JSON in this format:
{{
  "queries": [
    "variation 1",
    "variation 2",
    "variation 3"
  ]
}}
"""

response = llm.invoke(prompt)

# Remove Markdown code fences if present
response_text = response.content.strip()

response_text = re.sub(
    r"^```(?:json)?\s*|\s*```$",
    "",
    response_text,
    flags=re.IGNORECASE
).strip()

# Parse and validate JSON
try:
    result = json.loads(response_text)
    query_variations = QueryVariations(**result).queries

except (json.JSONDecodeError, ValueError) as e:
    print("Raw model response:")
    print(response.content)
    raise ValueError(
        "Could not parse query variations. Try running the script again."
    ) from e

print("Generated Query Variations:")

for i, variation in enumerate(query_variations, 1):
    print(f"{i}. {variation}")

print("\n" + "=" * 60)

# ──────────────────────────────────────────────────────────────────
# STEP 2: RETRIEVE DOCUMENTS FOR EACH QUERY
# ──────────────────────────────────────────────────────────────────

retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

all_retrieval_results = []

for i, query in enumerate(query_variations, 1):

    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")

    docs = retriever.invoke(query)

    all_retrieval_results.append(docs)

    print(f"Retrieved {len(docs)} documents:\n")

    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:300]}\n")

    print("-" * 50)

print("\n" + "=" * 60)
print("Multi-Query Retrieval Complete!")
