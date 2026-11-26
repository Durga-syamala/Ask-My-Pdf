
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion import extract_pdf, chunk_documents
from retrieval import HybridRetriever
from evaluation import run_evaluation


PDF_PATH = PROJECT_ROOT / "data" / "uploads" / "sample_notes.pdf"


def test_evaluation():

    # Extract PDF
    documents = extract_pdf(str(PDF_PATH))

    # Create chunks
    chunks = chunk_documents(documents)

    # Initialize retriever
    retriever = HybridRetriever(chunks)

    # Dynamic evaluation questions
    questions = [
        "What is the Solar System?",
        "Which is the largest planet?",
        "Where is the asteroid belt located?"
    ]

    # Run evaluation
    metrics = run_evaluation(
        retriever,
        questions
    )

    print("\nEvaluation Results:")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    assert metrics["Number of questions"] == 3

    print("\nEVALUATION TEST PASSED!")


if __name__ == "__main__":
    test_evaluation()
