"""
Index builder — creates one ChromaDB collection per domain,
embedded with BAAI/bge-small-en-v1.5 (a stronger embedding
model than MiniLM, distinct from the other RAG repo).

ChromaDB persists to disk at .chromadb/ so re-ingestion is
only needed when the source data changes.
"""

from pathlib import Path

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import Document


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE      = 256   # smaller chunks → tighter retrieval precision
CHUNK_OVERLAP   = 32


def _configure_settings():
    """Configure global LlamaIndex settings (no OpenAI default)."""
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL,
        embed_batch_size=32,
    )
    Settings.node_parser = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    # LLM is set per-query, not globally
    Settings.llm = None


def build_domain_index(
    domain: str,
    documents: list[Document],
    chroma_dir: Path,
) -> VectorStoreIndex:
    """
    Build (or reload) a VectorStoreIndex for a single domain,
    backed by a persistent ChromaDB collection.
    """
    _configure_settings()

    chroma_dir.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))

    collection = chroma_client.get_or_create_collection(
        name=domain,
        metadata={"hnsw:space": "cosine"},
    )
    vector_store     = ChromaVectorStore(chroma_collection=collection)
    storage_context  = StorageContext.from_defaults(vector_store=vector_store)

    # If collection is empty, ingest; otherwise load existing
    if collection.count() == 0:
        print(f"  Indexing {len(documents)} documents → [{domain}]…")
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True,
        )
    else:
        print(f"  Loading existing index [{domain}]  ({collection.count()} vectors)")
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
        )

    return index


def build_all_indexes(
    domain_docs: dict[str, list[Document]],
    chroma_dir: Path,
) -> dict[str, VectorStoreIndex]:
    """Build one index per domain and return a domain → index mapping."""
    return {
        domain: build_domain_index(domain, docs, chroma_dir)
        for domain, docs in domain_docs.items()
    }
