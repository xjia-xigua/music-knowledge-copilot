"""PDF document loader for music knowledge base."""

from pathlib import Path

from pypdf import PdfReader


def load_pdf(file_path: str) -> dict:
    """Load a single PDF and extract text with metadata.

    Args:
        file_path: Path to the PDF file.

    Returns:
        Dictionary with 'text' (full text), 'pages' (list of page texts),
        and 'metadata' (source info).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    reader = PdfReader(str(path))
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"page_number": i + 1, "text": text.strip()})

    full_text = "\n\n".join(p["text"] for p in pages)

    return {
        "text": full_text,
        "pages": pages,
        "metadata": {
            "source": path.name,
            "total_pages": len(reader.pages),
            "extracted_pages": len(pages),
        },
    }


def load_pdfs_from_directory(directory: str) -> list[dict]:
    """Load all PDFs from a directory.

    Args:
        directory: Path to directory containing PDF files.

    Returns:
        List of loaded document dictionaries.
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    pdf_files = sorted(dir_path.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in {directory}")

    documents = []
    for pdf_file in pdf_files:
        doc = load_pdf(str(pdf_file))
        documents.append(doc)

    return documents


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load PDF documents")
    parser.add_argument("--input", required=True, help="Path to PDF file or directory")
    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_file():
        result = load_pdf(args.input)
        print(f"Loaded: {result['metadata']['source']}")
        print(f"Pages: {result['metadata']['extracted_pages']}/{result['metadata']['total_pages']}")
    elif input_path.is_dir():
        results = load_pdfs_from_directory(args.input)
        for doc in results:
            print(f"Loaded: {doc['metadata']['source']} ({doc['metadata']['extracted_pages']} pages)")
    else:
        print(f"Path not found: {args.input}")
