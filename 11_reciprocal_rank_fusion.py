from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from pydantic import BaseModel
from typing import List
from collections import defaultdict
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
# STEP 1: GENERATE MULTIPLE QUERY VARIATIONS
# ──────────────────────────────────────────────────────────────────

prompt = f"""
Generate exactly 3 different variations of this search query.
Keep the meaning the same but approach it from different angles.

Original query: {original_query}

Return ONLY valid JSON in this format:
{{"queries": ["variation 1", "variation 2", "variation 3"]}}
"""

response = llm.invoke(prompt)
response_text = response.content.strip()

# Remove Markdown code fences, if present
response_text = re.sub(
    r"^```(?:json)?\s*|\s*```$",
    "",
    response_text,
    flags=re.IGNORECASE
).strip()

try:
    result = json.loads(response_text)
    query_variations = QueryVariations(**result).queries
except (json.JSONDecodeError, ValueError) as e:
    print("Raw model response:", response.content)
    raise ValueError("Could not parse query variations.") from e

print("Generated Query Variations:")
for i, variation in enumerate(query_variations, 1):
    print(f"{i}. {variation}")

print("\n" + "=" * 60)

# ──────────────────────────────────────────────────────────────────
# STEP 2: SEARCH WITH EACH QUERY VARIATION
# ──────────────────────────────────────────────────────────────────

retriever = db.as_retriever(search_kwargs={"k": 5})
all_retrieval_results = []

# Include the original query as well
all_queries = [original_query] + query_variations

for i, query in enumerate(all_queries, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")

    docs = retriever.invoke(query)
    all_retrieval_results.append(docs)

    print(f"Retrieved {len(docs)} documents:\n")

    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")

    print("-" * 50)

print("\nMulti-Query Retrieval Complete!")

# ──────────────────────────────────────────────────────────────────
# STEP 3: RECIPROCAL RANK FUSION (RRF)
# ──────────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(chunk_lists, k=60, verbose=True):
    rrf_scores = defaultdict(float)
    all_unique_chunks = {}
    chunk_id_map = {}
    chunk_counter = 1

    if verbose:
        print("\n" + "=" * 60)
        print("APPLYING RECIPROCAL RANK FUSION")
        print("=" * 60)
        print(f"Using k={k}\n")

    for query_idx, chunks in enumerate(chunk_lists, 1):
        if verbose:
            print(f"Processing Query {query_idx} results:")

        for position, chunk in enumerate(chunks, 1):
            chunk_content = chunk.page_content

            if chunk_content not in chunk_id_map:
                chunk_id_map[chunk_content] = f"Chunk_{chunk_counter}"
                chunk_counter += 1

            chunk_id = chunk_id_map[chunk_content]
            all_unique_chunks[chunk_content] = chunk

            position_score = 1 / (k + position)
            rrf_scores[chunk_content] += position_score

            if verbose:
                print(
                    f"  Position {position}: {chunk_id} "
                    f"+{position_score:.4f} "
                    f"(total: {rrf_scores[chunk_content]:.4f})"
                )
                print(f"    Preview: {chunk_content[:80]}...")

        if verbose:
            print()

    sorted_chunks = sorted(
        [
            (all_unique_chunks[content], score)
            for content, score in rrf_scores.items()
        ],
        key=lambda item: item[1],
        reverse=True
    )

    if verbose:
        print(
            f"RRF complete: {len(sorted_chunks)} unique chunks "
            f"from {len(chunk_lists)} queries."
        )

    return sorted_chunks


fused_results = reciprocal_rank_fusion(
    all_retrieval_results,
    k=60,
    verbose=True
)

# ──────────────────────────────────────────────────────────────────
# STEP 4: DISPLAY FINAL FUSED RESULTS
# ──────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("FINAL RRF RANKING")
print("=" * 60)

print(f"\nTop {min(10, len(fused_results))} documents:\n")

for rank, (doc, rrf_score) in enumerate(fused_results[:10], 1):
    print(f"RANK {rank} | RRF Score: {rrf_score:.4f}")
    print(f"{doc.page_content[:200]}...")
    print("-" * 50)

print(f"\nFused {len(fused_results)} unique chunks.")

# ──────────────────────────────────────────────────────────────────
# STEP 5: OPTIONAL FINAL ANSWER USING OLLAMA
# ──────────────────────────────────────────────────────────────────

top_docs = [doc for doc, score in fused_results[:5]]

if top_docs:
    context = "\n\n".join(doc.page_content for doc in top_docs)

    answer_prompt = f"""
Answer the question using only the context below.
If the answer is not supported by the context, say you
do not have enough information. Do not invent facts.

Context:
{context}

Question:
{original_query}

Answer:
"""

    answer = llm.invoke(answer_prompt)

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(answer.content)
else:
    print("No documents retrieved. Check your ChromaDB path and contents.")
