"""Text chunking strategies for document processing."""

from dataclasses import dataclass


@dataclass
class Chunk:
    """A chunk of text with metadata for retrieval."""

    text: str
    chunk_id: str
    source: str
    page_number: int
    start_char: int
    end_char: int


def chunk_text(
    text: str,
    source: str,
    page_number: int,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    """Split text into overlapping chunks.

    Args:
        text: Text to split.
        source: Source document name.
        page_number: Page number in source document.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        List of Chunk objects.
    """
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = start + chunk_size

        # Try to break at sentence boundary
        if end < len(text):
            last_period = text.rfind(".", start, end)
            last_newline = text.rfind("\n", start, end)
            break_point = max(last_period, last_newline)
            if break_point > start:
                end = break_point + 1

        chunk_text_content = text[start:end].strip()

        if chunk_text_content:
            chunk_id = f"{source}_p{page_number}_c{chunk_index}"
            chunks.append(
                Chunk(
                    text=chunk_text_content,
                    chunk_id=chunk_id,
                    source=source,
                    page_number=page_number,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_index += 1

        start = end - chunk_overlap
        if start >= len(text):
            break

    return chunks


def chunk_document(document: dict, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """Chunk an entire loaded document (from pdf_loader).

    Args:
        document: Document dict from pdf_loader with 'pages' and 'metadata'.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between chunks.

    Returns:
        List of all chunks from the document.
    """
    source = document["metadata"]["source"]
    all_chunks = []

    for page in document["pages"]:
        page_chunks = chunk_text(
            text=page["text"],
            source=source,
            page_number=page["page_number"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(page_chunks)

    return all_chunks
