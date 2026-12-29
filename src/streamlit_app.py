
"""Streamlit frontend for Document GraphRAG."""

import sys
from pathlib import Path

import streamlit as st


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ==================================================
# IMPORT EXISTING PROJECT MODULES
# ==================================================

from app import AppError, retrieve_context
from graphrag_retriever import GraphRAGRetriever
from llm_generator import LLMGenerator, LLMGeneratorError
from src.document_manager import DocumentManager


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Document GraphRAG",
    page_icon="📚",
    layout="wide"
)


# ==================================================
# INITIALIZE COMPONENTS
# ==================================================

@st.cache_resource
def get_document_manager():
    return DocumentManager()


@st.cache_resource
def get_retriever():
    return GraphRAGRetriever()


@st.cache_resource
def get_llm_generator():
    return LLMGenerator()


manager = get_document_manager()


# ==================================================
# HEADER
# ==================================================

st.title("📚 Document GraphRAG")

st.markdown(
    """
    **Knowledge Graph Enhanced Retrieval Augmented Generation**

    Upload PDF documents, manage your document library,
    and ask questions using the GraphRAG retrieval pipeline.
    """
)

st.divider()


# ==================================================
# SIDEBAR: PDF UPLOAD
# ==================================================

st.sidebar.title("📁 Document Management")

st.sidebar.subheader("Upload PDF Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload PDF documents to your document library."
)

if uploaded_files:

    if st.sidebar.button(
        "Upload Documents",
        type="primary",
        use_container_width=True
    ):

        successful_uploads = 0

        for uploaded_file in uploaded_files:

            try:

                document = manager.upload_document(uploaded_file)

                st.sidebar.success(
                    f"Uploaded: {document['original_filename']}"
                )

                successful_uploads += 1

            except Exception as exc:

                st.sidebar.error(
                    f"{uploaded_file.name}: {exc}"
                )

        if successful_uploads > 0:
            st.rerun()


# ==================================================
# SIDEBAR: DOCUMENT LIBRARY
# ==================================================

st.sidebar.divider()
st.sidebar.subheader("📚 Document Library")

documents = manager.list_documents()

if documents:

    st.sidebar.caption(
        f"Total documents: {len(documents)}"
    )

    for document in documents:

        with st.sidebar.expander(
            document["original_filename"]
        ):

            st.write(
                f"**Document ID:** {document['document_id']}"
            )

            st.write(
                f"**Status:** {document['status']}"
            )

            st.write(
                f"**Pages:** {document['total_pages']}"
            )

            st.write(
                f"**Chunks:** {document['total_chunks']}"
            )

            st.caption(
                f"Uploaded: {document['uploaded_at']}"
            )

else:

    st.sidebar.info(
        "No documents uploaded yet."
    )


# ==================================================
# MAIN: QUESTION ANSWERING
# ==================================================

st.header("💬 Ask Questions")

st.info(
    "The current question-answering pipeline uses your existing "
    "indexed research paper. Newly uploaded PDFs are registered "
    "in SQLite but are not yet processed or indexed."
)

question = st.text_area(
    "Enter your question:",
    placeholder=(
        "How does a knowledge graph improve "
        "retrieval augmented generation?"
    ),
    height=110
)

top_k = st.slider(
    "Number of final source chunks",
    min_value=1,
    max_value=10,
    value=5
)


# ==================================================
# ASK QUESTION
# ==================================================

if st.button(
    "🔍 Ask Question",
    type="primary"
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        try:

            # --------------------------------------
            # STEP 1: LOAD RETRIEVER
            # --------------------------------------

            retriever = get_retriever()

            # --------------------------------------
            # STEP 2: RETRIEVE CONTEXT
            # --------------------------------------

            with st.spinner(
                "Searching FAISS and knowledge graphs..."
            ):

                chunks = retrieve_context(
                    retriever,
                    question.strip(),
                    int(top_k)
                )

            if not chunks:

                st.warning(
                    "No relevant information was retrieved."
                )

            else:

                # ----------------------------------
                # STEP 3: GENERATE ANSWER
                # ----------------------------------

                generator = get_llm_generator()

                with st.spinner(
                    "Generating answer using Llama 3.1..."
                ):

                    answer = generator.generate_answer(
                        question=question.strip(),
                        chunks=chunks
                    )

                # ----------------------------------
                # STEP 4: DISPLAY ANSWER
                # ----------------------------------

                st.subheader("📝 Generated Answer")

                st.markdown(answer)

                # ----------------------------------
                # STEP 5: DISPLAY SOURCES
                # ----------------------------------

                st.subheader("📖 Retrieved Sources")

                for index, chunk in enumerate(
                    chunks,
                    start=1
                ):

                    with st.expander(
                        f"Source {index}"
                    ):

                        st.write(
                            getattr(chunk, "text", str(chunk))
                        )

                        st.write(
                            "**Chunk ID:**",
                            getattr(chunk, "chunk_id", "Not available")
                        )

                        st.write(
                            "**Source document:**",
                            getattr(chunk, "source", "Not available")
                        )

                        metadata = getattr(
                            chunk,
                            "metadata",
                            {}
                        )

                        if not isinstance(metadata, dict):
                            metadata = {}

                        pages = (
                            metadata.get("page_numbers")
                            or metadata.get("page_number")
                            or metadata.get("pages")
                        )

                        if pages is not None:

                            st.write(
                                "**Page(s):**",
                                pages
                            )

                        score = getattr(
                            chunk,
                            "score",
                            None
                        )

                        if score is not None:

                            st.write(
                                "**Reranker score:**",
                                score
                            )

        except AppError as exc:

            st.error(
                f"Retrieval error: {exc}"
            )

        except LLMGeneratorError as exc:

            st.error(
                f"LLM generation error: {exc}"
            )

        except Exception as exc:

            st.error(
                f"Application error: {exc}"
            )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Document GraphRAG | FAISS | NetworkX | YAKE | "
    "BGE Reranker | Llama 3.1 through Ollama"
)
