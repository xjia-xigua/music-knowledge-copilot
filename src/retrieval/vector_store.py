"""FAISS vector store for semantic search."""

import json
from pathlib import Path

import faiss
import numpy as np

from src.ingestion.chunker import Chunk
from src.ingestion.embedder import generate_embedding


class VectorStore:
    """FAISS-based vector store for chunk retrieval."""

    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine sim with normalized vectors)
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]):
        """Add chunks and their embeddings to the store.

        Args:
            chunks: List of Chunk objects.
            embeddings: Corresponding embedding vectors.
        """
        vectors = np.array(embeddings, dtype=np.float32)
        # Normalize for cosine similarity
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search for most relevant chunks.

        Args:
            query: Search query text.
            top_k: Number of results to return.

        Returns:
            List of dicts with 'chunk' and 'score'.
        """
        query_embedding = generate_embedding(query)
        query_vector = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append({
                    "chunk": self.chunks[idx],
                    "score": float(score),
                })

        return results

    def save(self, directory: str):
        """Save index and chunk metadata to disk.

        Args:
            directory: Directory to save files.
        """
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(dir_path / "index.faiss"))

        chunks_data = [
            {
                "text": c.text,
                "chunk_id": c.chunk_id,
                "source": c.source,
                "page_number": c.page_number,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
            for c in self.chunks
        ]
        with open(dir_path / "chunks.json", "w") as f:
            json.dump(chunks_data, f)

    def load(self, directory: str):
        """Load index and chunk metadata from disk.

        Args:
            directory: Directory containing saved files.
        """
        dir_path = Path(directory)

        self.index = faiss.read_index(str(dir_path / "index.faiss"))

        with open(dir_path / "chunks.json") as f:
            chunks_data = json.load(f)

        self.chunks = [
            Chunk(
                text=c["text"],
                chunk_id=c["chunk_id"],
                source=c["source"],
                page_number=c["page_number"],
                start_char=c["start_char"],
                end_char=c["end_char"],
            )
            for c in chunks_data
        ]
