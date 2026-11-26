# AskMyPDF – AI-Powered Document Question Answering System

## 📌 Project Overview

AskMyPDF is an AI-powered PDF Question Answering application that allows users to upload one or multiple PDF documents and ask questions based on their content.

The application uses Retrieval-Augmented Generation (RAG), Hybrid Search, and Cross-Encoder Reranking to retrieve relevant information and generate accurate answers with document and page citations.

If the requested information is not available in the uploaded documents, the application provides a fallback response instead of generating unsupported information.

## 🎯 Key Features

- Upload and process multiple PDF documents.
- Extract text from PDF files.
- Split extracted text into overlapping chunks.
- Generate semantic embeddings using Sentence Transformers.
- Perform dense retrieval using FAISS.
- Perform keyword-based retrieval using BM25.
- Combine search results using Reciprocal Rank Fusion (RRF).
- Improve retrieval relevance using Cross-Encoder Reranking.
- Generate answers using Groq LLM.
- Display source document names and page citations.
- View retrieved document chunks and reranking scores.
- Evaluate document retrieval using custom questions.
- Handle questions that cannot be answered from uploaded documents.

## 🏗️ System Architecture

1. **PDF Upload:** Users upload one or multiple PDF files through Streamlit.
2. **Text Extraction:** PyMuPDF extracts text and page information.
3. **Chunking:** Extracted text is divided into chunks of approximately 800 characters with 150 characters of overlap.
4. **Embedding Generation:** Sentence Transformers generate semantic embeddings.
5. **Hybrid Retrieval:** FAISS performs dense vector retrieval and BM25 performs keyword-based retrieval.
6. **Result Fusion:** Reciprocal Rank Fusion combines retrieval results.
7. **Reranking:** A Cross-Encoder model reranks the retrieved chunks.
8. **Answer Generation:** Groq LLM generates answers using the retrieved context.
9. **Citation Generation:** The application displays source document names and page numbers.
10. **Evaluation:** Users can enter custom questions to evaluate retrieval coverage.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| Streamlit | Web application interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| FAISS | Dense vector search |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Hybrid search result fusion |
| Cross-Encoder | Document reranking |
| Groq API | LLM answer generation |
| NumPy | Numerical operations |
| Scikit-learn | Supporting ML utilities |

## 🤖 Models Used

**Embedding Model:**
`sentence-transformers/all-MiniLM-L6-v2`

**Reranking Model:**
`cross-encoder/ms-marco-MiniLM-L-6-v2`

**LLM:**
`openai/gpt-oss-120b` through Groq API.

## 📂 Project Structure

```text
AskMyPdf/
│
├── app.py
├── ingestion.py
├── retrieval.py
├── generation.py
├── evaluation.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
│
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_evaluation.py
│
└── data/
    ├── uploads/
    └── evaluation/
        └── eval_dataset.json
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
```

### 2. Navigate to the project directory

```bash
cd AskMyPdf
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Configure the Groq API key

Create a `.env` file in the project root directory.

Add:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your own Groq API key. Never upload the `.env` file to GitHub.

### 7. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🚀 How to Use

1. Start the Streamlit application.
2. Upload one or multiple PDF documents.
3. Click **Process Documents**.
4. Wait for text extraction, embedding generation, and indexing.
5. Enter a question in the Question Answering section.
6. Click **Get Answer**.
7. View the generated answer and source citations.
8. Expand the retrieved chunks section to inspect retrieved content.
9. Enter evaluation questions in the RAG Evaluation section.
10. Click **Run Evaluation** to view retrieval evaluation results.

## 📊 Evaluation

The application supports dynamic retrieval evaluation using user-provided questions.

Current evaluation outputs include:

- Number of evaluation questions.
- Retrieval coverage indicator.
- Evaluation type.

**Note:** Without labeled relevant source pages, the current Recall@5 and MRR fields represent retrieval coverage indicators, not true Recall@5 and MRR. Proper retrieval metrics require ground-truth relevant document and page labels.

## 🧪 Testing

The project includes test files for the major components.

Run individual tests from the `tests` directory:

```bash
python test_ingestion.py
python test_retrieval.py
python test_generation.py
python test_evaluation.py
```

The generation test makes a Groq API request and may consume API quota.

## 🔐 Security

- API credentials are stored in a local `.env` file.
- The `.env` file should be excluded from version control.
- Uploaded PDF documents should not be committed to a public repository unless sharing is authorized.

## 🔮 Future Enhancements

- Ground-truth-based Recall@5 and MRR evaluation.
- Answer-quality evaluation using reference answers.
- Support for scanned PDFs using OCR.
- Conversation history and chat memory.
- Improved PDF processing and caching.
- Export answers and citations.
- Deployment to a cloud hosting platform.

## 👩‍💻 Project Information

**Project Name:** AskMyPDF – AI Document Question Answering System

**Category:** AI Engineering / Retrieval-Augmented Generation (RAG)

**Primary Language:** Python

**Interface:** Streamlit

**LLM Provider:** Groq

---

*AskMyPDF – Making document understanding easier with AI.*