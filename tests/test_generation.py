
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion import extract_pdf, chunk_documents
from retrieval import HybridRetriever
from generation import generate_answer


PDF_PATH = PROJECT_ROOT / "data" / "uploads" / "sample_notes.pdf"


def test_generation():

    # Check PDF exists
    assert PDF_PATH.exists(), f"PDF not found: {PDF_PATH}"

    # Extract PDF
    documents = extract_pdf(str(PDF_PATH))

    chunks = chunk_documents(documents)

    # Initialize retriever
    retriever = HybridRetriever(chunks)

    question = "What is the largest planet?"

    # Hybrid retrieval
    candidates = retriever.hybrid_search(
        question,
        top_k=5
    )

    assert candidates, "No retrieval results found!"

    # Reranking
    reranked = retriever.rerank(
        question,
        candidates,
        top_k=3
    )

    assert reranked, "No reranked documents found!"

    # Generate answer using Groq
    answer = generate_answer(
        question,
        reranked
    )

    assert isinstance(answer, str), "Answer should be a string!"
    assert answer.strip(), "Generated answer is empty!"

    print("\nGenerated Answer:")
    print(answer)

    print("\nGENERATION TEST PASSED!")


if __name__ == "__main__":
    test_generation()
