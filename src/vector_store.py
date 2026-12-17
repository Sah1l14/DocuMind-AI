
import faiss
import json
import re
import numpy as np

from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []
        self.bm25 = None
        self.tokenized_chunks = []

    def _tokenize(self, text):
        return re.findall(r"\b[a-zA-Z0-9_+-]+\b", text.lower())

    def build(self, chunks):
        if not chunks:
            raise ValueError("No text chunks available.")

        self.chunks = chunks

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(embeddings, dtype="float32")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        self.tokenized_chunks = [
            self._tokenize(text) for text in texts
        ]

        self.bm25 = BM25Okapi(self.tokenized_chunks)

    def search(self, query, top_k=3, semantic_weight=0.6):
        if self.index is None or self.bm25 is None:
            raise ValueError("Build or load the vector store first.")

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 0 <= semantic_weight <= 1:
            raise ValueError("semantic_weight must be between 0 and 1.")

        k = min(top_k, len(self.chunks))

        # Semantic retrieval using FAISS
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(query_embedding, dtype="float32")

        semantic_scores, semantic_indices = self.index.search(
            query_embedding,
            len(self.chunks)
        )

        # Keyword retrieval using BM25
        query_tokens = self._tokenize(query)
        keyword_scores = self.bm25.get_scores(query_tokens)

        # Arrange semantic scores in the original chunk order
        semantic = np.zeros(len(self.chunks), dtype="float32")
        semantic[semantic_indices[0]] = semantic_scores[0]

        # Normalize both ranking score sets
        semantic_min = float(np.min(semantic))
        semantic_max = float(np.max(semantic))

        if semantic_max > semantic_min:
            semantic = (
                (semantic - semantic_min) /
                (semantic_max - semantic_min)
            )
        else:
            semantic = np.zeros_like(semantic)

        keyword_min = float(np.min(keyword_scores))
        keyword_max = float(np.max(keyword_scores))

        if keyword_max > keyword_min:
            keyword = (
                (keyword_scores - keyword_min) /
                (keyword_max - keyword_min)
            )
        else:
            keyword = np.zeros_like(keyword_scores)

        # Combine semantic and keyword scores
        combined_scores = (
            semantic_weight * semantic +
            (1 - semantic_weight) * keyword
        )

        ranked_indices = np.argsort(combined_scores)[::-1][:k]

        results = []

        for index in ranked_indices:
            result = self.chunks[int(index)].copy()
            result["score"] = float(combined_scores[index])
            result["semantic_score"] = float(semantic[index])
            result["keyword_score"] = float(keyword[index])
            results.append(result)

        return results

    def save(self, folder_path="models/faiss_index"):
        if self.index is None or self.bm25 is None:
            raise ValueError("Build the vector store before saving.")

        folder = Path(folder_path)
        folder.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(folder / "index.faiss"))

        with open(folder / "chunks.json", "w", encoding="utf-8") as file:
            json.dump(self.chunks, file, ensure_ascii=False, indent=2)

        print("Hybrid search database saved successfully!")

    def load(self, folder_path="models/faiss_index"):
        folder = Path(folder_path)

        index_path = folder / "index.faiss"
        chunks_path = folder / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError("Saved vector database not found.")

        self.index = faiss.read_index(str(index_path))

        with open(chunks_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        if self.index.ntotal != len(self.chunks):
            raise ValueError("Vector index and chunk count do not match.")

        self.tokenized_chunks = [
            self._tokenize(chunk["text"]) for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_chunks)

        print("Hybrid search database loaded successfully!")
