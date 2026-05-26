"""Tests for text chunking."""

from src.ingestion.chunker import Chunk, chunk_document, chunk_text


class TestChunkText:
    def test_basic_chunking(self):
        text = "This is a test sentence. Another sentence here. And one more."
        chunks = chunk_text(text, source="test.pdf", page_number=1, chunk_size=30, chunk_overlap=5)

        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_empty_text_returns_empty(self):
        chunks = chunk_text("", source="test.pdf", page_number=1)
        assert chunks == []

    def test_whitespace_only_returns_empty(self):
        chunks = chunk_text("   \n\t  ", source="test.pdf", page_number=1)
        assert chunks == []

    def test_chunk_metadata(self):
        text = "A short piece of text for testing."
        chunks = chunk_text(text, source="music_theory.pdf", page_number=3)

        assert chunks[0].source == "music_theory.pdf"
        assert chunks[0].page_number == 3
        assert "music_theory.pdf" in chunks[0].chunk_id

    def test_chunk_ids_are_unique(self):
        text = "Word " * 500
        chunks = chunk_text(text, source="test.pdf", page_number=1, chunk_size=50, chunk_overlap=10)

        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs should be unique"

    def test_overlap_exists(self):
        text = "Word " * 200
        chunks = chunk_text(text, source="test.pdf", page_number=1, chunk_size=50, chunk_overlap=10)

        if len(chunks) >= 2:
            # Check that the end of one chunk overlaps with start of next
            assert chunks[0].end_char > chunks[1].start_char

    def test_small_text_single_chunk(self):
        text = "Short text."
        chunks = chunk_text(text, source="test.pdf", page_number=1, chunk_size=500)

        assert len(chunks) == 1
        assert chunks[0].text == "Short text."


class TestChunkDocument:
    def test_chunk_document(self):
        document = {
            "pages": [
                {"page_number": 1, "text": "Page one content. With multiple sentences."},
                {"page_number": 2, "text": "Page two content. Also with sentences."},
            ],
            "metadata": {"source": "test_book.pdf"},
        }
        chunks = chunk_document(document, chunk_size=100)

        assert len(chunks) > 0
        assert all(c.source == "test_book.pdf" for c in chunks)

    def test_chunk_document_empty_pages(self):
        document = {
            "pages": [],
            "metadata": {"source": "empty.pdf"},
        }
        chunks = chunk_document(document)
        assert chunks == []
