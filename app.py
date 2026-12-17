
import psutil
import tempfile
from pathlib import Path

import streamlit as st

from src.pdf_processor import extract_multiple_pdfs
from src.text_splitter import split_documents
from src.vector_store import VectorStore
from src.qa_engine import QAEngine


st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("DocuMind AI")
st.caption("Local Document Intelligence Assistant")

st.write(
    "Upload PDF documents, ask questions, and explore "
    "relevant information with document and page references."
)

# Initialize session state
if "qa_engine" not in st.session_state:
    st.session_state.qa_engine = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_names" not in st.session_state:
    st.session_state.document_names = []


# Sidebar
with st.sidebar:
    st.header("Upload Documents")

    st.divider()
    st.subheader("System Monitor")

    cpu_usage = psutil.cpu_percent(interval=0.5)
    memory = psutil.virtual_memory()

    st.metric("CPU Usage", f"{cpu_usage}%")
    st.progress(cpu_usage / 100)

    st.metric(
        "RAM Usage",
        f"{memory.percent}%",
        help=(
            f"{memory.used / (1024 ** 3):.2f} GB used "
            f"of {memory.total / (1024 ** 3):.2f} GB"
        )
    )
    st.progress(memory.percent / 100)

    st.divider()

    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:
            with st.spinner("Extracting and indexing documents..."):

                try:
                    with tempfile.TemporaryDirectory() as temp_dir:

                        pdf_paths = []

                        for uploaded_file in uploaded_files:
                            file_path = (
                                Path(temp_dir) / uploaded_file.name
                            )

                            file_path.write_bytes(
                                uploaded_file.getvalue()
                            )

                            pdf_paths.append(file_path)

                        # Extract PDF text
                        pages, errors = extract_multiple_pdfs(
                            pdf_paths
                        )

                        if not pages:
                            st.error(
                                "No readable PDF text was found."
                            )

                            for error in errors:
                                st.write(error)

                        else:
                            # Split extracted text into chunks
                            chunks = split_documents(pages)

                            # Build hybrid search database
                            vector_store = VectorStore()
                            vector_store.build(chunks)
                            vector_store.save()

                            # Initialize QA engine
                            qa_engine = QAEngine(vector_store)

                            st.session_state.qa_engine = qa_engine

                            st.session_state.document_names = [
                                file.name
                                for file in uploaded_files
                                if not any(
                                    error["document"] == file.name
                                    for error in errors
                                )
                            ]

                            st.session_state.messages = []

                            st.success(
                                "Documents processed successfully!"
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "PDF Files",
                                len(st.session_state.document_names)
                            )

                            col2.metric(
                                "Pages Extracted",
                                len(pages)
                            )

                            col3.metric(
                                "Text Chunks",
                                len(chunks)
                            )

                            if errors:
                                st.warning(
                                    "Some documents could not be processed."
                                )

                                for error in errors:
                                    st.write(
                                        f"{error['document']}: "
                                        f"{error['error']}"
                                    )

                except Exception as error:
                    st.error(
                        f"Processing failed: {error}"
                    )

    st.divider()

    st.subheader("Indexed Documents")

    if st.session_state.document_names:

        for document in st.session_state.document_names:
            st.write(f"PDF: {document}")

    else:
        st.info("No documents processed yet.")


# Main question-answering area
st.subheader("Ask Your Documents")

if st.session_state.qa_engine is None:

    st.info(
        "Upload and process your PDF documents "
        "to start asking questions."
    )

else:

    # Display previous conversation
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("View Document Sources"):

                    for source in message["sources"]:

                        st.write(
                            f"{source['document']} "
                            f"- Page {source['page']}"
                        )

    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching your documents..."):

                try:
                    result = (
                        st.session_state.qa_engine.answer_question(
                            question,
                            top_k=5
                        )
                    )

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if sources:

                        with st.expander("View Document Sources"):

                            for source in sources:

                                st.write(
                                    f"**{source['document']}** "
                                    f"- Page **{source['page']}**"
                                )

                    else:
                        st.info(
                            "No document sources were found."
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    st.error(
                        f"Question processing failed: {error}"
                    )
