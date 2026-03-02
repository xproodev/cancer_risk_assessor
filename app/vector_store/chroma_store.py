"""ChromaDB vector store implementation."""
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import time

import chromadb
from chromadb.config import Settings as ChromaSettings

try:
    from vertexai.language_models import TextEmbeddingModel
    vertexai_available = True
except ImportError:
    vertexai_available = False

from app.config import settings


class VertexAIEmbeddings:
    """Vertex AI embedding function for ChromaDB."""

    def __init__(self, model_name: str = None):
        """
        Initialize Vertex AI embeddings.

        Args:
            model_name: The Vertex AI embedding model to use
        """
        self.model_name = model_name or settings.embedding_model
        if not vertexai_available:
            raise ImportError(
                "Vertex AI is not available. Please install google-cloud-aiplatform "
                "and set GOOGLE_APPLICATION_CREDENTIALS."
            )
        self.model = TextEmbeddingModel.from_pretrained(self.model_name)

    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            input: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        if not input:
            return []

        # Support multiple Vertex AI SDK variants:
        # - Older SDKs: TextEmbeddingModel.get_embeddings(List[str])
        # - Newer wrappers may expose single-item embed APIs.
        try:
            if hasattr(self.model, "get_embeddings"):
                results = self.model.get_embeddings(input)
                return [r.values for r in results]
        except Exception as e:
            print(f"Error generating batch embeddings: {e}")

        embeddings = []
        for text in input:
            try:
                if hasattr(self.model, "embed_text"):
                    result = self.model.embed_text(text)
                    embeddings.append(result.values)
                elif hasattr(self.model, "get_embeddings"):
                    result = self.model.get_embeddings([text])[0]
                    embeddings.append(result.values)
                else:
                    raise AttributeError("No supported embedding method found on TextEmbeddingModel")
            except Exception as e:
                print(f"Error generating embedding: {e}")
                # Return zero vector as fallback
                embeddings.append([0.0] * 768)
        return embeddings


class ChromaVectorStore:
    """ChromaDB-based vector store for NG12 guidelines."""

    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None,
        embedding_model: str = None,
    ):
        """
        Initialize the ChromaDB vector store.

        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
            embedding_model: Name of the embedding model
        """
        self.persist_directory = persist_directory or settings.chroma_persist_directory
        self.collection_name = collection_name or settings.collection_name

        # Create persist directory
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )

        # Initialize embedding function
        self.embedding_fn = VertexAIEmbeddings(embedding_model)

        # Get or create collection
        self.collection = None
        self._init_collection()

    def _init_collection(self):
        """Initialize or get existing collection."""
        try:
            # Try to get existing collection
            self.collection = self.client.get_collection(
                name=self.collection_name,
                embedding_function=self.embedding_fn,
            )
            print(f"Loaded existing collection: {self.collection_name}")
            print(f"Document count: {self.collection.count()}")
        except Exception:
            # Create new collection
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_fn,
                metadata={"description": "NICE NG12 Cancer Guidelines"}
            )
            print(f"Created new collection: {self.collection_name}")

    def add_documents(self, chunks: List[Dict]) -> None:
        """
        Add document chunks to the vector store.

        Args:
            chunks: List of chunks with 'content' and 'metadata' keys
        """
        if not chunks:
            print("No chunks to add")
            return

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            chunk_id = chunk["metadata"]["chunk_id"]
            ids.append(chunk_id)
            documents.append(chunk["content"])
            metadatas.append(chunk["metadata"])

        # Add in batches to avoid overwhelming the API
        batch_size = 50
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i + batch_size]
            batch_docs = documents[i:i + batch_size]
            batch_metadata = metadatas[i:i + batch_size]

            self.collection.add(
                ids=batch_ids,
                documents=batch_docs,
                metadatas=batch_metadata
            )
            print(f"Added batch {i // batch_size + 1}: {len(batch_ids)} chunks")
            time.sleep(0.5)  # Rate limiting

        print(f"Successfully added {len(ids)} documents to collection")

    def search(
        self,
        query: str,
        n_results: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Search for similar documents.

        Args:
            query: Search query text
            n_results: Number of results to return
            where: Optional metadata filter

        Returns:
            List of search results with content and metadata
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
        )

        # Format results
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append({
                "chunk_id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if "distances" in results else None,
            })

        return formatted_results

    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection."""
        return {
            "name": self.collection_name,
            "count": self.collection.count(),
            "persist_directory": self.persist_directory,
        }

    def reset(self) -> None:
        """Reset the collection (delete all data)."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
        )
        print(f"Reset collection: {self.collection_name}")


def format_citations(results: List[Dict]) -> List[Dict]:
    """
    Format search results into citations.

    Args:
        results: Search results from vector store

    Returns:
        Formatted citations
    """
    citations = []
    for result in results:
        metadata = result.get("metadata", {})
        citations.append({
            "source": "NG12 PDF",
            "page": metadata.get("page", "Unknown"),
            "chunk_id": metadata.get("chunk_id", "Unknown"),
            "excerpt": result.get("content", "")[:200] + "..."
        })
    return citations
