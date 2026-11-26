
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion import extract_pdf, chunk_documents

PDF_PATH = PROJECT_ROOT / "data" / "uploads" / "sample_notes.pdf"


def test_pdf_ingestion():

    assert PDF_PATH.exists(), "PDF file not found!"

    documents = extract_pdf(str(PDF_PATH))

    assert len(documents) > 0, "No pages extracted!"

    print("Pages extracted:", len(documents))

    chunks = chunk_documents(documents)

    assert len(chunks) > 0, "No chunks created!"

    print("Chunks created:", len(chunks))

    print("\nFirst chunk:")
    print(chunks[0]["text"][:200])

    print("\nINGESTION TEST PASSED!")


if __name__ == "__main__":
    test_pdf_ingestion()
