
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion import extract_pdf, chunk_documents
from retrieval import HybridRetriever


PDF_PATH = PROJECT_ROOT / "data" / "uploads" / "sample_notes.pdf"


def test_retrieval():

    documents = extract_pdf(str(PDF_PATH))

    chunks = chunk_documents(documents)

    retriever = HybridRetriever(chunks)

    question = "What is the largest planet?"

    # Hybrid Retrieval
    candidates = retriever.hybrid_search(
        question,
        top_k=10
    )

    assert candidates, "Hybrid retrieval returned no results!"

    print("Hybrid retrieval results:", len(candidates))

    # Cross-Encoder Reranking
    reranked = retriever.rerank(
        question,
        candidates,
        top_k=5
    )

    assert reranked, "Reranking returned no results!"

    print("\nTop retrieved result:")
    print(reranked[0]["text"][:300])

    print("\nRETRIEVAL TEST PASSED!")


if __name__ == "__main__":
    test_retrieval()
