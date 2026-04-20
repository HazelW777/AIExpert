"""
Think Fast, Talk Smart - LlamaIndex Vector Index Builder
=========================================================

Converts scraped transcripts into a persistent vector index for RAG queries.
Run this once; the index is saved to ./storage and reused by app.py.

Usage:
    1. Add your OpenAI API key to .env:
         OPENAI_API_KEY=sk-xxx

    2. Install dependencies:
         pip install llama-index llama-index-embeddings-openai llama-index-llms-openai

    3. Place scraped transcripts in ./data/

    4. Run:
         python build_index.py

Output:
    ./storage/  — persisted vector index files loaded by app.py
"""

import os
from dotenv import load_dotenv

load_dotenv()

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

# =========== Config (read from .env, defaults shown) ===========
TRANSCRIPTS_DIR = os.getenv("TRANSCRIPTS_DIR", "./data")
STORAGE_DIR     = os.getenv("STORAGE_DIR", "./storage")
EMBED_MODEL     = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL       = os.getenv("LLM_MODEL", "gpt-4o-mini")
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "80"))
# ===============================================================


def setup_settings():
    api_key = os.getenv("OPENAI_API_KEY")
    Settings.embed_model = OpenAIEmbedding(model=EMBED_MODEL, api_key=api_key)
    Settings.llm = OpenAI(model=LLM_MODEL, api_key=api_key, temperature=0.2)
    Settings.node_parser = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    print(f"[Settings] embed={EMBED_MODEL}, llm={LLM_MODEL}, "
          f"chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")


def load_documents():
    if not os.path.isdir(TRANSCRIPTS_DIR):
        raise FileNotFoundError(f"Directory not found: {TRANSCRIPTS_DIR}")

    reader = SimpleDirectoryReader(
        input_dir=TRANSCRIPTS_DIR,
        required_exts=[".txt"],
        recursive=False,
    )
    docs = reader.load_data()
    print(f"[Load] Loaded {len(docs)} documents")

    for doc in docs:
        filename = doc.metadata.get("file_name", "")
        # Parse title from filename: "01_281_Be_Clear.txt" -> "281 Be Clear"
        clean_title = (
            filename.replace(".txt", "")
            .split("_", 1)[-1]
            .replace("_", " ")
        )
        doc.metadata["episode"] = clean_title
        doc.metadata["source"] = filename

    return docs


def build_index(docs):
    print(f"[Build] Chunking + embedding {len(docs)} documents...")
    print("        This calls the OpenAI API and incurs token costs.")
    print("        Estimated cost for 15 episodes: $0.01 ~ $0.05")

    index = VectorStoreIndex.from_documents(
        docs,
        show_progress=True,
    )

    index.storage_context.persist(persist_dir=STORAGE_DIR)
    print(f"[Save] Index saved to: {os.path.abspath(STORAGE_DIR)}")

    return index


def verify_index(index):
    print("\n[Verify] Testing retrieval...")
    query_engine = index.as_query_engine(similarity_top_k=3)

    test_question = "How do I manage speaking anxiety?"
    print(f"        Question: {test_question}")

    response = query_engine.query(test_question)
    print(f"        Answer: {str(response)[:300]}...")

    print("\n        Retrieved sources:")
    for i, node in enumerate(response.source_nodes, 1):
        ep = node.metadata.get("episode", "unknown")
        score = node.score if node.score else 0
        print(f"          {i}. [{score:.3f}] {ep}")


def main():
    setup_settings()
    docs = load_documents()
    index = build_index(docs)
    verify_index(index)
    print("\n Done! Load the index in your RAG script like this:")
    print("""
    from llama_index.core import StorageContext, load_index_from_storage
    storage_context = StorageContext.from_defaults(persist_dir="./storage")
    index = load_index_from_storage(storage_context)
    query_engine = index.as_query_engine()
    """)


if __name__ == "__main__":
    main()
