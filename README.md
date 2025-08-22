# PdfMini

A PDF processing and RAG (Retrieval-Augmented Generation) application built with Python and Streamlit.

## Features

- PDF document processing and text extraction
- Vector database storage using ChromaDB
- RAG-based question answering
- Streamlit web interface
- Sample PDF generation for testing

## Project Structure

```
PdfMini/
├── data/                   # PDF documents directory
├── chroma_db/             # Vector database storage
├── rag_pdf_mini.py        # Core RAG functionality
├── streamlit_app.py       # Web interface
├── make_sample_pdfs.py    # Sample PDF generator
└── README.md              # This file
```

## Installation

1. Clone the repository:
```bash
git clone <your-github-repo-url>
cd PdfMini
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Place your PDF documents in the `data/` directory
2. Run the Streamlit app:
```bash
streamlit run streamlit_app.py
```

3. Or use the core RAG functionality directly:
```bash
python rag_pdf_mini.py
```

## Dependencies

- streamlit
- chromadb
- pypdf
- sentence-transformers
- langchain

## License

[Add your license here]
