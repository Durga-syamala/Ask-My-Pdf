
#import fitz
import pymupdf
from typing import List, Dict

def extract_pdf(file_path: str) -> List[Dict]:
    """
    Extract text page by page from PDF.
    """

    documents = []

    #pdf = fitz.open(file_path)
    pdf = pymupdf.open(file_path)
    for page_number, page in enumerate(pdf):

        text = page.get_text("text").strip()

        if text:
            documents.append({
                "text": text,
                "page": page_number + 1,
                "source": file_path.split("/")[-1]
            })

    pdf.close()

    return documents

def chunk_documents(
    documents: List[Dict],
    chunk_size: int = 800,
    overlap: int = 150
) -> List[Dict]:

    chunks = []

    for document in documents:

        text = document["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "page": document["page"],
                    "source": document["source"]
                })

            start += chunk_size - overlap

    return chunks