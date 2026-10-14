# RAG1 — Retrieval-Augmented Generation

A beginner-friendly implementation of a **Retrieval-Augmented Generation (RAG) system** using Python, LangChain, ChromaDB, Hugging Face embeddings, and a locally running Qwen 2.5 model through Ollama.

This project demonstrates how to build a system that retrieves relevant information from custom documents and uses a Large Language Model (LLM) to generate context-aware answers.

## Overview

Traditional LLMs can generate incorrect or outdated information when they lack relevant context. RAG addresses this limitation by retrieving information from a knowledge base before generating an answer.

RAG1 implements the following workflow:

1. Load documents from a local directory.
2. Split documents into smaller text chunks.
3. Convert chunks into vector embeddings.
4. Store embeddings in ChromaDB.
5. Retrieve relevant chunks based on a user query.
6. Pass the retrieved context to a local LLM.
7. Generate an answer grounded in the retrieved documents.

## Architecture

```text
          Custom Documents
                 |
                 v
       Document Ingestion
                 |
                 v
         Text Chunking
                 |
                 v
    Hugging Face Embeddings
                 |
                 v
            ChromaDB
                 |
                 v
           User Query
                 |
                 v
      Semantic Retrieval
                 |
                 v
       Retrieved Context
                 |
                 v
       Ollama + Qwen 2.5
                 |
                 v
          Final Answer
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline and component integration |
| ChromaDB | Persistent vector database |
| Hugging Face | Text embedding generation |
| `all-MiniLM-L6-v2` | Sentence embedding model |
| Ollama | Local LLM runtime |
| Qwen 2.5 (1.5B) | Context-based answer generation |

## Project Structure

```text
RAG1/
├── docs/
│   └── Company text documents
├── db/
│   └── chroma_db/
├── 1_Ingestion_pipeline.py
├── 2_Retrieval_pipeline.py
└── README.md
```

The `docs/` directory contains the source text files. The `db/chroma_db/` directory stores the persistent vector database generated during ingestion.

## Features

- **Document ingestion:** Loads text documents from a local directory.
- **Text chunking:** Splits documents into manageable chunks using `CharacterTextSplitter`.
- **Semantic embeddings:** Uses the `sentence-transformers/all-MiniLM-L6-v2` model.
- **Persistent vector storage:** Stores embeddings in ChromaDB using cosine similarity.
- **Semantic retrieval:** Retrieves the top five relevant chunks for a query.
- **Local answer generation:** Uses Qwen 2.5 (1.5B) through Ollama.
- **Context-grounded responses:** Instructs the model to answer using the retrieved information.
- **Local execution:** Runs the language model locally through Ollama instead of requiring a hosted LLM API.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/amrisha433/RAG1.git
cd RAG1
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install langchain langchain-community langchain-chroma langchain-huggingface langchain-ollama sentence-transformers
```

### 4. Install and start Ollama

Install Ollama from [ollama.com](https://ollama.com/).

Download the model:

```bash
ollama pull qwen2.5:1.5b
```

Make sure the Ollama service is running before executing the retrieval pipeline.

### 5. Add your documents

Place your `.txt` files inside the `docs/` directory.

For example:

```text
docs/
├── Google.txt
├── Microsoft.txt
├── NVIDIA.txt
├── SpaceX.txt
└── Tesla.txt
```

Use your own text documents if you prefer a different knowledge base.

## Running the Project

### Step 1: Ingest documents

```bash
python 1_Ingestion_pipeline.py
```

This script loads documents, splits them into chunks, generates embeddings, and stores them in ChromaDB.

### Step 2: Retrieve information and generate answers

```bash
python 2_Retrieval_pipeline.py
```

This script retrieves relevant document chunks for a query and passes them to Qwen 2.5 through Ollama to generate the final answer.

**Note:** Run ingestion again when you add or modify source documents, so the vector database reflects the updated content.

## Example

**Sample query:**

```text
How much did Microsoft pay to acquire GitHub?
```

The system searches the indexed documents, retrieves relevant information, and generates a response using the retrieved context.

The actual answer depends on the contents of the documents in the knowledge base.

## Key Concepts Learned

- Retrieval-Augmented Generation (RAG)
- Document loading and text chunking
- Vector embeddings and semantic similarity
- Vector databases and persistent storage
- Information retrieval
- Prompt engineering and context grounding
- Local LLM inference using Ollama
- Integration of LangChain components

## Future Improvements

- Hybrid search combining semantic retrieval and BM25 keyword search.
- Cross-encoder reranking to improve the relevance of retrieved documents.
- Support for PDF and other document formats.
- Improved evaluation of retrieval quality and answer accuracy.
- A user-friendly interface for interacting with the RAG system.
- Support for larger or alternative embedding and language models.

## Learning Project

RAG1 is a hands-on project focused on understanding and implementing the core components of a Retrieval-Augmented Generation pipeline, from document ingestion to context-aware answer generation.

## Author

**Amrisha Maurya**

GitHub: [@amrisha433](https://github.com/amrisha433)
