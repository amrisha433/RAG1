#WITHOUT OPENAI API KEY

import os

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def load_documents(docs_path="docs"):
    """Load all text files from the docs directory."""

    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"The directory '{docs_path}' does not exist. "
            "Please create it and add your .txt files."
        )

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        show_progress=True
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(
            f"No .txt files found in '{docs_path}'. "
            "Please add your documents."
        )

    print(f"\nFound {len(documents)} document(s).")

    for i, doc in enumerate(documents):
        print(f"\nDocument {i + 1}:")
        print(f"  Source: {doc.metadata.get('source')}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:200]}...")

        if len(doc.page_content.strip()) == 0:
            print("  ⚠️ WARNING: This document is empty!")

    return documents


def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    """Split documents into smaller chunks."""

    print("\nSplitting documents into chunks...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )

    chunks = text_splitter.split_documents(documents)

    if len(chunks) == 0:
        raise ValueError(
            "No chunks were created. Make sure your documents contain text."
        )

    print(f"Created {len(chunks)} chunks.")

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i + 1} ---")
        print(f"Source: {chunk.metadata.get('source')}")
        print(f"Length: {len(chunk.page_content)} characters")
        print("Content:")
        print(chunk.page_content)
        print("-" * 50)

    if len(chunks) > 5:
        print(f"\n... and {len(chunks) - 5} more chunks")

    return chunks


def create_embedding_model():
    """Create a local Hugging Face embedding model."""

    print("\nLoading local embedding model...")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Embedding model loaded successfully.")

    return embedding_model


def create_vector_store(
    chunks,
    persist_directory="db/chroma_db"
):
    """Create and persist ChromaDB vector store."""

    print("\nCreating embeddings and storing in ChromaDB...")

    embedding_model = create_embedding_model()

    print("\n--- Creating vector store ---")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )

    print("--- Finished creating vector store ---")

    print(
        f"\nVector store created and saved to: "
        f"{persist_directory}"
    )

    return vectorstore


def load_existing_vector_store(
    persist_directory="db/chroma_db"
):
    """Load an existing ChromaDB vector store."""

    print("\nLoading existing vector store...")

    embedding_model = create_embedding_model()

    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model
    )

    print(
        f"Loaded existing vector store with "
        f"{vectorstore._collection.count()} chunks."
    )

    return vectorstore


def main():
    """Main RAG ingestion pipeline."""

    print("=== RAG Document Ingestion Pipeline ===\n")

    docs_path = "docs"
    persistent_directory = "db/chroma_db"

    # --------------------------------------------------
    # Check whether vector store already exists
    # --------------------------------------------------

    if os.path.exists(persistent_directory):

        print(
            "✅ Vector store already exists."
        )

        vectorstore = load_existing_vector_store(
            persistent_directory
        )

        print(
            "\n✅ Existing vector store loaded successfully!"
        )

        return vectorstore

    # --------------------------------------------------
    # Step 1: Load documents
    # --------------------------------------------------

    print(
        "Persistent directory does not exist. "
        "Initializing vector store...\n"
    )

    documents = load_documents(docs_path)

    # --------------------------------------------------
    # Step 2: Split documents
    # --------------------------------------------------

    chunks = split_documents(documents)

    # --------------------------------------------------
    # Step 3: Create vector store
    # --------------------------------------------------

    vectorstore = create_vector_store(
        chunks,
        persistent_directory
    )

    print(
        "\n✅ Ingestion complete!"
    )

    print(
        "Your documents are now ready for RAG queries."
    )

    return vectorstore


if __name__ == "__main__":
    main()

#with OPENAI API KEY


# import os 
# from langchain_community.document_loaders import TextLoader, DirectoryLoader 
# from langchain_text_splitters import CharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
# from langchain_chroma import Chroma
# from dotenv import load_dotenv

# load_dotenv()

# def load_documents(docs_path="docs"):
#     """Load all text files from the docs directory"""
#     print(f"Loading documents from {docs_path}...")
    
#     # Check if docs directory exists
#     if not os.path.exists(docs_path):
#         raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your company files.")
    
#     # Load all .txt files from the docs directory
#     loader = DirectoryLoader(
#         path=docs_path,
#         glob="*.txt",
#         loader_cls=TextLoader
#     )
    
#     documents = loader.load()
    
#     if len(documents) == 0:
#         raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")
    
   
#     for i, doc in enumerate(documents[:2]):  # Show first 2 documents
#         print(f"\nDocument {i+1}:")
#         print(f"  Source: {doc.metadata['source']}")
#         print(f"  Content length: {len(doc.page_content)} characters")
#         print(f"  Content preview: {doc.page_content[:100]}...")
#         print(f"  metadata: {doc.metadata}")

#     return documents

# def split_documents(documents, chunk_size=1000, chunk_overlap=0):
#     """Split documents into smaller chunks with overlap"""
#     print("Splitting documents into chunks...")
    
#     text_splitter = CharacterTextSplitter(
#         chunk_size=chunk_size, 
#         chunk_overlap=chunk_overlap
#     )
    
#     chunks = text_splitter.split_documents(documents)
    
#     if chunks:
    
#         for i, chunk in enumerate(chunks[:5]):
#             print(f"\n--- Chunk {i+1} ---")
#             print(f"Source: {chunk.metadata['source']}")
#             print(f"Length: {len(chunk.page_content)} characters")
#             print(f"Content:")
#             print(chunk.page_content)
#             print("-" * 50)
        
#         if len(chunks) > 5:
#             print(f"\n... and {len(chunks) - 5} more chunks")
    
#     return chunks

# def create_vector_store(chunks, persist_directory="db/chroma_db"):
#     """Create and persist ChromaDB vector store"""
#     print("Creating embeddings and storing in ChromaDB...")
        
#     embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
#     # Create ChromaDB vector store
#     print("--- Creating vector store ---")
#     vectorstore = Chroma.from_documents(
#         documents=chunks,
#         embedding=embedding_model,
#         persist_directory=persist_directory, 
#         collection_metadata={"hnsw:space": "cosine"}
#     )
#     print("--- Finished creating vector store ---")
    
#     print(f"Vector store created and saved to {persist_directory}")
#     return vectorstore

# def main():
#     """Main ingestion pipeline"""
#     print("=== RAG Document Ingestion Pipeline ===\n")
    
#     # Define paths
#     docs_path = "docs"
#     persistent_directory = "db/chroma_db"
    
#     # Check if vector store already exists
#     if os.path.exists(persistent_directory):
#         print("✅ Vector store already exists. No need to re-process documents.")
        
#         embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
#         vectorstore = Chroma(
#             persist_directory=persistent_directory,
#             embedding_function=embedding_model, 
#             collection_metadata={"hnsw:space": "cosine"}
#         )
#         print(f"Loaded existing vector store with {vectorstore._collection.count()} documents")
#         return vectorstore
    
#     print("Persistent directory does not exist. Initializing vector store...\n")
    
#     # Step 1: Load documents
#     documents = load_documents(docs_path)  

#     # Step 2: Split into chunks
#     chunks = split_documents(documents)
    
#     # # Step 3: Create vector store
#     vectorstore = create_vector_store(chunks, persistent_directory)
    
#     print("\n✅ Ingestion complete! Your documents are now ready for RAG queries.")
#     return vectorstore

# if __name__ == "__main__":
#     main()




# documents = [
#    Document(
#        page_content="Google LLC is an American multinational corporation and technology company focusing on online advertising, search engine technology, cloud computing, computer software, quantum computing, e-commerce, consumer electronics, and artificial intelligence (AI).",
#        metadata={'source': 'docs/google.txt'}
#    ),
#    Document(
#        page_content="Microsoft Corporation is an American multinational corporation and technology conglomerate headquartered in Redmond, Washington.",
#        metadata={'source': 'docs/microsoft.txt'}
#    ),
#    Document(
#        page_content="Nvidia Corporation is an American technology company headquartered in Santa Clara, California.",
#        metadata={'source': 'docs/nvidia.txt'}
#    ),
#    Document(
#        page_content="Space Exploration Technologies Corp., commonly referred to as SpaceX, is an American space technology company headquartered at the Starbase development site in Starbase, Texas.",
#        metadata={'source': 'docs/spacex.txt'}
#    ),
#    Document(
#        page_content="Tesla, Inc. is an American multinational automotive and clean energy company headquartered in Austin, Texas.",
#        metadata={'source': 'docs/tesla.txt'}
#    )
# ]
