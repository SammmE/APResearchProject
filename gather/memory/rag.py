"""RAG memory – embeds turns into ChromaDB and retrieves top-K similar."""

import chromadb
from sentence_transformers import SentenceTransformer

from gather.config import EMBED_MODEL, RAG_TOP_K


class RAGMemory:
    """Retrieval-augmented memory backed by an ephemeral ChromaDB collection."""

    def __init__(self, game_id: int) -> None:
        self.game_id = game_id
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.chroma_client = chromadb.Client()
        self.collection_name = f"game_{game_id}"
        self.collection = self.chroma_client.create_collection(name=self.collection_name)
        self.doc_count: int = 0

    def _embed(self, text: str) -> list[float]:
        """Produce a single embedding vector for the given text."""
        return self.embedder.encode(text).tolist()

    def record(self, turn_number: int, game_state_summary: str,
               action: str, reasoning: str) -> None:
        """Compose a document string and add it to the ChromaDB collection."""
        doc = f"Turn {turn_number}: [{game_state_summary}] → Action: {action}. Reason: {reasoning}"
        embedding = self._embed(doc)
        self.collection.add(
            ids=[f"turn_{turn_number}"],
            documents=[doc],
            embeddings=[embedding],
        )
        self.doc_count += 1

    def retrieve(self, current_summary: str) -> str:
        """Query for top RAG_TOP_K results. Returns joined string or empty."""
        if self.doc_count == 0:
            return ""
        n_results = min(RAG_TOP_K, self.doc_count)
        query_embedding = self._embed(current_summary)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )
        docs = results.get("documents", [[]])[0]
        return "\n".join(docs)

    def reset(self) -> None:
        """Delete and recreate the collection."""
        self.chroma_client.delete_collection(name=self.collection_name)
        self.collection = self.chroma_client.create_collection(name=self.collection_name)
        self.doc_count = 0
