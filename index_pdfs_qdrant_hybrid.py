#!/usr/bin/env python3
"""
Index a folder of PDFs with LlamaIndex using Qdrant as the vector database.
Uses SentenceSplitter with chunk_size=512 and hybrid (dense + sparse) search.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.postprocessor.cohere_rerank import CohereRerank
from qdrant_client import QdrantClient


# ---------------------------------------------------------------------------
# Configuration – adjust these or set via environment variables
# ---------------------------------------------------------------------------
PDF_DIR = os.environ.get("PDF_DIR", "pdfs")
QDRANT_PATH = os.environ.get("QDRANT_PATH", "./qdrant_data")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "pdf_documents")
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
BATCH_SIZE = 20  # nodes per batch for sparse vector encoding


def get_embed_model():
    """Use OpenAI embeddings if OPENAI_API_KEY is set, else a local fallback."""
    if os.environ.get("OPENAI_API_KEY"):
        from llama_index.embeddings.openai import OpenAIEmbedding
        return OpenAIEmbedding()
    # Local fallback (no API key required)
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")


def build_index(pdf_dir: str, qdrant_path: str, collection_name: str) -> VectorStoreIndex:
    """
    Load PDFs from pdf_dir, split with SentenceSplitter(512), index into Qdrant with hybrid search.
    """
    pdf_path = Path(pdf_dir)
    if not pdf_path.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {pdf_path}")

    # Load PDFs
    reader = SimpleDirectoryReader(
        input_dir=str(pdf_path),
        required_exts=[".pdf"],
        recursive=True,
    )
    documents = reader.load_data()
    if not documents:
        raise ValueError(f"No PDF documents found in {pdf_dir}")

    # SentenceSplitter with chunk size 512
    text_splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # Qdrant client and vector store with hybrid search enabled
    client = QdrantClient(path=qdrant_path)
    vector_store = QdrantVectorStore(
        collection_name=collection_name,
        client=client,
        enable_hybrid=True,
        batch_size=BATCH_SIZE,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Build index: documents -> SentenceSplitter -> embed + sparse -> Qdrant
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[text_splitter],
        embed_model=get_embed_model(),
        show_progress=True,
    )
    return index


def load_index_from_qdrant(qdrant_path: str, collection_name: str):
    """
    Load an existing VectorStoreIndex from Qdrant (no PDF re-indexing).
    Use this when the collection is already populated (e.g. after running main once).
    """
    client = QdrantClient(path=qdrant_path)
    vector_store = QdrantVectorStore(
        collection_name=collection_name,
        client=client,
        enable_hybrid=True,
        batch_size=BATCH_SIZE,
    )
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=get_embed_model(),
    )
    return index


# Cohere Rerank: number of nodes to return after reranking (improves accuracy of top results)
RERANK_TOP_N = 3


def query_hybrid(
    index: VectorStoreIndex,
    question: str,
    similarity_top_k: int = 10,
    sparse_top_k: int = 12,
    rerank_top_n: int = RERANK_TOP_N,
    use_reranker: bool = True,
):
    """
    Run a hybrid (dense + sparse) search, optionally rerank with Cohere, and return the response.
    When use_reranker is True, retrieves more candidates then returns the top rerank_top_n (default 3).
    """
    node_postprocessors = []
    if use_reranker and os.environ.get("COHERE_API_KEY"):
        node_postprocessors.append(
            CohereRerank(api_key=os.environ["COHERE_API_KEY"], top_n=rerank_top_n)
        )
    elif use_reranker:
        raise ValueError("COHERE_API_KEY is required for Cohere Rerank. Set it or pass use_reranker=False.")

    query_engine = index.as_query_engine(
        similarity_top_k=similarity_top_k,
        sparse_top_k=sparse_top_k,
        vector_store_query_mode="hybrid",
        node_postprocessors=node_postprocessors,
    )
    return query_engine.query(question)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Index PDFs with LlamaIndex + Qdrant (hybrid search)")
    parser.add_argument("--pdf-dir", default=PDF_DIR, help="Folder containing PDF files")
    parser.add_argument("--qdrant-path", default=QDRANT_PATH, help="Qdrant storage path")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Qdrant collection name")
    parser.add_argument("--query", type=str, help="Optional: run a hybrid search query after indexing")
    parser.add_argument("--similarity-top-k", type=int, default=10, help="Candidates to retrieve before rerank")
    parser.add_argument("--sparse-top-k", type=int, default=12)
    parser.add_argument("--rerank-top-n", type=int, default=RERANK_TOP_N, help="Top N after Cohere rerank")
    parser.add_argument("--no-rerank", action="store_true", help="Skip Cohere reranker (no COHERE_API_KEY needed)")
    args = parser.parse_args()

    print("Loading PDFs and building index (SentenceSplitter chunk_size=512, Qdrant hybrid)...")
    index = build_index(args.pdf_dir, args.qdrant_path, args.collection)
    print("Indexing complete.")

    if args.query:
        print(f"\nQuery (hybrid): {args.query}")
        response = query_hybrid(
            index,
            args.query,
            similarity_top_k=args.similarity_top_k,
            sparse_top_k=args.sparse_top_k,
            rerank_top_n=args.rerank_top_n,
            use_reranker=not args.no_rerank,
        )
        print(response)
        if response.source_nodes:
            print(f"\nRetrieved {len(response.source_nodes)} source node(s).")
    else:
        print("\nNo --query provided. Example: python index_pdfs_qdrant_hybrid.py --query 'Your question here'")


if __name__ == "__main__":
    main()
