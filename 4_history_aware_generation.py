from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


# -----------------------------------
# 1. Connect to ChromaDB
# -----------------------------------

persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)


# -----------------------------------
# 2. Set up local AI model
# -----------------------------------

model = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)


# -----------------------------------
# 3. Store conversation history
# -----------------------------------

chat_history = []


# -----------------------------------
# 4. Ask Question
# -----------------------------------

def ask_question(user_question):

    print(f"\n--- You asked: {user_question} ---")


    # -----------------------------------
    # Step 1: Make question standalone
    # -----------------------------------

    if chat_history:

        messages = [
            SystemMessage(
                content=(
                    "Given the chat history, rewrite the new question "
                    "to be standalone and searchable. "
                    "Resolve references such as 'it', 'this', 'that', "
                    "or 'the company' using the conversation history. "
                    "Return ONLY the rewritten question."
                )
            )
        ] + chat_history + [
            HumanMessage(
                content=f"New question: {user_question}"
            )
        ]

        result = model.invoke(messages)

        search_question = result.content.strip()

        print(f"Searching for: {search_question}")

    else:

        search_question = user_question


    # -----------------------------------
    # Step 2: Retrieve relevant documents
    # -----------------------------------

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} relevant documents:")

    for i, doc in enumerate(docs, 1):

        lines = doc.page_content.split("\n")[:2]

        preview = "\n".join(lines)

        print(f"  Doc {i}: {preview}...")


    # -----------------------------------
    # Step 3: Create final prompt
    # -----------------------------------

    documents_text = "\n".join(
        [
            f"- {doc.page_content}"
            for doc in docs
        ]
    )

    combined_input = f"""
Based on the following documents, answer the user's question.

Question:
{user_question}

Documents:
{documents_text}

Instructions:
- Use ONLY the information provided in the documents.
- Do NOT use your own knowledge.
- Do NOT guess or make up information.
- Pay attention to the exact wording of the question.
- If the answer is not available in the documents, say:

"I don't have enough information to answer that question based on the provided documents."

Give a clear and concise answer.
"""


    # -----------------------------------
    # Step 4: Generate final answer
    # -----------------------------------

    messages = [
        SystemMessage(
            content=(
                "You are a helpful RAG assistant. "
                "Answer questions using only the provided documents."
            )
        )
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(messages)

    answer = result.content


    # -----------------------------------
    # Step 5: Save conversation history
    # -----------------------------------

    chat_history.append(
        HumanMessage(content=user_question)
    )

    chat_history.append(
        AIMessage(content=answer)
    )


    print(f"Answer: {answer}")

    return answer


# -----------------------------------
# 6. Simple Chat Loop
# -----------------------------------

def start_chat():

    print("Ask me questions! Type 'quit' to exit.")

    while True:

        question = input("\nYour question: ")

        if question.lower() == "quit":

            print("Goodbye!")

            break

        ask_question(question)


# -----------------------------------
# 7. Run the application
# -----------------------------------

if __name__ == "__main__":
    start_chat()