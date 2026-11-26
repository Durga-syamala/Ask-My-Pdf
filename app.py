
import re
from pathlib import Path

import streamlit as st

from ingestion import extract_pdf, chunk_documents
from retrieval import HybridRetriever
from generation import generate_answer
from evaluation import run_evaluation


# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="AskMyPDF",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AskMyPDF - AI Document Q&A")

st.write(
    "Upload PDFs and ask questions using "
    "AI-powered document retrieval."
)


# --------------------------------
# Project Paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------
# Initialize Session State
# --------------------------------

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# --------------------------------
# PDF Upload Section
# --------------------------------

st.subheader("1. Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# --------------------------------
# Process Documents
# --------------------------------

if st.button(
    "Process Documents",
    type="primary"
):

    if not uploaded_files:

        st.warning(
            "Please upload at least one PDF."
        )

    else:

        all_chunks = []
        processed_names = []

        progress = st.progress(0)

        try:

            for i, uploaded_file in enumerate(
                uploaded_files
            ):

                file_path = (
                    UPLOAD_DIR / uploaded_file.name
                )

                # Save uploaded PDF
                with open(file_path, "wb") as file:

                    file.write(
                        uploaded_file.getbuffer()
                    )

                # Extract PDF text
                documents = extract_pdf(
                    str(file_path)
                )

                # Create chunks
                chunks = chunk_documents(
                    documents,
                    chunk_size=800,
                    overlap=150
                )

                all_chunks.extend(chunks)

                processed_names.append(
                    uploaded_file.name
                )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            if not all_chunks:

                st.session_state.chunks = []
                st.session_state.retriever = None
                st.session_state.processed_files = []

                st.error(
                    "No extractable text found. "
                    "Please check whether the PDFs "
                    "contain selectable text."
                )

            else:

                with st.spinner(
                    "Creating embeddings and search indexes..."
                ):

                    retriever = HybridRetriever(
                        all_chunks
                    )

                st.session_state.chunks = all_chunks

                st.session_state.retriever = retriever

                st.session_state.processed_files = (
                    processed_names
                )

                st.success(
                    f"Successfully processed "
                    f"{len(all_chunks)} chunks!"
                )

                st.info(
                    f"Processed {len(processed_names)} PDF document(s)."
                )

                with st.expander(
                    "View Processed Documents"
                ):

                    for name in processed_names:

                        st.write(f"📄 {name}")

        except Exception as error:

            st.error(
                f"Document processing failed: {error}"
            )


st.divider()


# --------------------------------
# Question Answering Section
# --------------------------------

st.subheader("2. Ask Your Documents")

question = st.text_input(
    "Enter your question",
    placeholder=(
        "Example: What is the main topic "
        "of this document?"
    )
)


if st.button(
    "Get Answer",
    type="primary"
):

    if st.session_state.retriever is None:

        st.warning(
            "Please upload and process PDFs first."
        )

    elif not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                retriever = (
                    st.session_state.retriever
                )

                # Step 1: Hybrid Retrieval
                candidates = retriever.hybrid_search(
                    question,
                    top_k=10
                )

                # Step 2: Cross-Encoder Reranking
                reranked_docs = retriever.rerank(
                    question,
                    candidates,
                    top_k=5
                )

                if not reranked_docs:

                    st.warning(
                        "No relevant information found "
                        "in the uploaded documents."
                    )

                else:

                    # Step 3: Generate Answer
                    result = generate_answer(
                        question,
                        reranked_docs
                    )

                    # Display Answer
                    st.markdown("### Answer")

                    st.write(result)

                    # --------------------------------
                    # Display Citations
                    # --------------------------------

                    st.markdown("### Citations")

                    cited_source_numbers = set(
                        int(number)
                        for number in re.findall(
                            r"[\[【]Source\s+(\d+)[\]】]",
                            result,
                            re.IGNORECASE
                        )
                    )

                    citations = []

                    for i, doc in enumerate(
                        reranked_docs,
                        start=1
                    ):

                        if i in cited_source_numbers:

                            citation = {
                                "source": doc["source"],
                                "page": doc["page"]
                            }

                            if citation not in citations:

                                citations.append(
                                    citation
                                )

                    if citations:

                        for citation in citations:

                            st.write(
                                f"📄 {citation['source']} | "
                                f"Page {citation['page']}"
                            )

                    else:

                        st.info(
                            "No explicit source references "
                            "were found in the generated answer."
                        )

                    # --------------------------------
                    # Retrieved Chunks
                    # --------------------------------

                    with st.expander(
                        "View Retrieved Document Chunks"
                    ):

                        for i, doc in enumerate(
                            reranked_docs,
                            start=1
                        ):

                            st.markdown(
                                f"**Retrieved Chunk {i}**"
                            )

                            st.write(doc["text"])

                            score = doc.get(
                                "rerank_score",
                                "Not available"
                            )

                            st.caption(
                                f"Source: {doc['source']} | "
                                f"Page: {doc['page']} | "
                                f"Rerank Score: {score}"
                            )

                            st.divider()

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )


st.divider()


# --------------------------------
# RAG Evaluation Section
# --------------------------------

st.subheader("3. RAG Evaluation")

st.write(
    "Evaluate document retrieval using your own questions."
)

evaluation_questions = st.text_area(
    "Enter evaluation questions "
    "(one question per line)",
    placeholder=(
        "What is the main topic of this document?\n"
        "What are the important points?\n"
        "What is the conclusion?"
    )
)


if st.button("Run Evaluation"):

    if st.session_state.retriever is None:

        st.warning(
            "Please process PDFs first."
        )

    elif not evaluation_questions.strip():

        st.warning(
            "Please enter at least one evaluation question."
        )

    else:

        try:

            questions = [
                q.strip()
                for q in evaluation_questions.splitlines()
                if q.strip()
            ]

            with st.spinner(
                "Evaluating document retrieval..."
            ):

                metrics = run_evaluation(
                    st.session_state.retriever,
                    questions
                )

            st.success(
                "Evaluation completed!"
            )

            st.markdown(
                "### Evaluation Results"
            )

            st.json(metrics)

            st.caption(
                "Without labeled relevant pages, "
                "retrieval coverage indicators are reported "
                "instead of true Recall@5 and MRR."
            )

        except Exception as error:

            st.error(
                f"Evaluation failed: {error}"
            )


# --------------------------------
# Footer
# --------------------------------

st.divider()

st.caption(
    "AskMyPDF | Hybrid Retrieval + FAISS + BM25 + "
    "Cross-Encoder Reranking + Groq LLM"
)
