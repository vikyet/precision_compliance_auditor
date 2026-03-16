#!/usr/bin/env python3
"""
Streamlit app: ask questions over your embedded PDFs (Qdrant + hybrid search + optional Cohere rerank).
"""

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from index_pdfs_qdrant_hybrid import (
    QDRANT_PATH,
    COLLECTION_NAME,
    load_index_from_qdrant,
    query_hybrid,
)


@st.cache_resource
def get_index():
    """Load the Qdrant index once and cache it."""
    return load_index_from_qdrant(QDRANT_PATH, COLLECTION_NAME)


st.set_page_config(page_title="PDF Q&A", page_icon="📄", layout="centered")
st.title("📄 Ask questions from your PDFs")
st.caption("Answers are retrieved from your embedded documents using hybrid search.")

index = get_index()

question = st.text_input(
    "Your question",
    placeholder="e.g. What are the main findings in the documents?",
    label_visibility="collapsed",
)

use_reranker = os.environ.get("COHERE_API_KEY") is not None
if not use_reranker:
    st.caption("Tip: set COHERE_API_KEY in .env to enable reranking for better answers.")

if question.strip():
    with st.spinner("Searching your documents..."):
        try:
            response = query_hybrid(index, question.strip(), use_reranker=use_reranker)
            answer = str(response.response) if response.response else "_No answer generated._"
            st.markdown("### Answer")
            st.markdown(answer)
            if response.source_nodes:
                with st.expander("View source chunks"):
                    for i, node in enumerate(response.source_nodes, 1):
                        st.markdown(f"**Chunk {i}**")
                        st.text(node.get_content()[:1500] + ("..." if len(node.get_content()) > 1500 else ""))
                        st.divider()
        except Exception as e:
            st.error(f"Error: {e}")
