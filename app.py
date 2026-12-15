"""Streamlit Web UI for Alexandria (document upload + grounded Q&A chat)."""

import tempfile
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma

from main import format_sources
from src.embeddings.embedder import get_embeddings
from src.rag.chain import DEFAULT_LLM_MODEL, ask_question, get_llm
from src.rag.ingest import ingest_path
from src.vectorstore.chroma_store import get_vector_store


PERSIST_DIR = "data/chroma_db"

# Configure browser tab title, icon, and centered layout
st.set_page_config(page_title="Alexandria — RAG Assistant", page_icon="📚", layout="centered")


# @st.cache_resource keeps the embedding model and Chroma connection in memory
# across Streamlit reruns, so we do not reload them on every button click
@st.cache_resource
def load_store() -> Chroma:
    """Initialize the embedding model and persistent Chroma vector store once."""
    embeddings = get_embeddings()
    return get_vector_store(embeddings=embeddings, persist_directory=PERSIST_DIR)


@st.cache_resource
def load_llm(model_name: str = DEFAULT_LLM_MODEL):
    """Load the Google Gemini chat model once and reuse it across reruns."""
    return get_llm(model_name=model_name)


store = load_store()

# --- Sidebar: upload documents and adjust retrieval settings ---
with st.sidebar:
    st.header("Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload TXT or PDF files",
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )

    if st.button("Index uploaded files", disabled=not uploaded_files):
        # Save uploaded bytes into a temporary folder using original filenames
        # so our loader preserves clean 'source' metadata
        with tempfile.TemporaryDirectory() as tmp_dir:
            with st.spinner("Indexing documents..."):
                total_chunks = 0
                for uploaded in uploaded_files:
                    file_path = Path(tmp_dir) / uploaded.name
                    file_path.write_bytes(uploaded.getbuffer())
                    total_chunks += ingest_path(file_path, store)

        st.success(f"Indexed {total_chunks} chunks from {len(uploaded_files)} file(s).")

    # Placed after indexing so the count updates immediately on the same run
    st.metric("Indexed chunks", len(store.get()["ids"]))

    st.divider()
    k = st.slider("Retrieved chunks (k)", min_value=1, max_value=10, value=5)

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# --- Main chat area ---
st.title("📚 Alexandria")
st.caption("Ask questions about your TXT and PDF documents (English & Greek).")

# st.session_state persists the chat history across Streamlit's top-to-bottom reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Redraw previous messages on every rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for src in message["sources"]:
                    st.markdown(f"- {src}")

# Walrus operator (:=) assigns the user's input to 'question' and checks if non-empty
if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating answer..."):
                llm = load_llm()
                response = ask_question(store=store, llm=llm, question=question, k=k)
            sources = format_sources(response.sources)
            st.markdown(response.answer)
            if sources:
                with st.expander("Sources"):
                    for src in sources:
                        st.markdown(f"- {src}")
            st.session_state.messages.append(
                {"role": "assistant", "content": response.answer, "sources": sources}
            )
        except Exception as err:
            st.error(f"Error: {err}")
