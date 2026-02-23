"""
Vector Store abstraction layer.
Supports ChromaDB and Databricks Vector Search.
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any
from enum import Enum
import logging
import os

logger = logging.getLogger(__name__)


class VectorStoreType(Enum):
    """Supported vector store providers."""
    CHROMADB = "chromadb"
    DATABRICKS = "databricks"


class BaseVectorStore(ABC):
    """Abstract base class for vector store providers."""
    
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
    
    @abstractmethod
    def query(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Query the vector store for similar documents."""
        pass
    
    @abstractmethod
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Add documents to the vector store."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the vector store is properly configured."""
        pass


class ChromaDBStore(BaseVectorStore):
    """ChromaDB vector store provider."""
    
    def __init__(
        self,
        collection_name: str = "regulations",
        persist_directory: Optional[str] = None
    ):
        super().__init__(collection_name)
        self.persist_directory = persist_directory or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        self._client = None
        self._collection = None
        
        try:
            import chromadb
            from chromadb.config import Settings
            
            self._client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
            self._collection = self._client.get_or_create_collection(collection_name)
        except ImportError:
            logger.warning("chromadb not installed")
        except Exception as e:
            logger.warning(f"Failed to initialize ChromaDB: {e}")
    
    def query(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if not self._collection:
            return []
        
        results = self._collection.query(
            query_texts=[query],
            n_results=k
        )
        
        documents = []
        if results and results.get("documents"):
            for i, doc in enumerate(results["documents"][0]):
                documents.append({
                    "content": doc,
                    "metadata": results.get("metadatas", [[]])[0][i] if results.get("metadatas") else {},
                    "id": results.get("ids", [[]])[0][i] if results.get("ids") else None
                })
        return documents
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        if not self._collection:
            raise ValueError("ChromaDB not initialized")
        
        ids = [doc.get("id", str(i)) for i, doc in enumerate(documents)]
        texts = [doc.get("content", "") for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]
        
        self._collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )
    
    def is_available(self) -> bool:
        return self._collection is not None


class DatabricksVectorStore(BaseVectorStore):
    """Databricks Vector Search provider."""
    
    def __init__(
        self,
        collection_name: str = "regulations",
        index_name: Optional[str] = None
    ):
        super().__init__(collection_name)
        self.host = os.getenv("DATABRICKS_HOST")
        self.token = os.getenv("DATABRICKS_TOKEN")
        self.index_name = index_name or os.getenv("DATABRICKS_VS_INDEX", f"compliance.{collection_name}_index")
        self._client = None
        
        if self.host and self.token:
            try:
                from databricks.vector_search.client import VectorSearchClient
                self._client = VectorSearchClient()
            except ImportError:
                logger.warning("databricks-vector-search not installed")
            except Exception as e:
                logger.warning(f"Failed to initialize Databricks Vector Search: {e}")
    
    def query(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if not self._client:
            return []
        
        try:
            index = self._client.get_index(self.index_name)
            results = index.similarity_search(
                query_text=query,
                num_results=k
            )
            
            documents = []
            for result in results.get("result", {}).get("data_array", []):
                documents.append({
                    "content": result[0] if result else "",
                    "metadata": {"score": result[1]} if len(result) > 1 else {},
                    "id": None
                })
            return documents
        except Exception as e:
            logger.error(f"Databricks Vector Search query failed: {e}")
            return []
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        # Databricks Vector Search uses Delta tables, not direct inserts
        raise NotImplementedError("Use Spark to write to Delta table backing this index")
    
    def is_available(self) -> bool:
        return self._client is not None


# Provider registry
_STORES = {
    VectorStoreType.CHROMADB: ChromaDBStore,
    VectorStoreType.DATABRICKS: DatabricksVectorStore,
}


def get_vector_store(
    store_type: Optional[str] = None,
    collection_name: str = "regulations",
    **kwargs
) -> BaseVectorStore:
    """
    Factory function to get a vector store provider.
    
    Args:
        store_type: One of 'chromadb', 'databricks'. 
                   Defaults to VECTOR_STORE env var or 'chromadb'.
        collection_name: Name of the collection/index.
        **kwargs: Provider-specific configuration.
    
    Returns:
        An initialized vector store instance.
    """
    store_str = store_type or os.getenv("VECTOR_STORE", "chromadb")
    
    try:
        store_enum = VectorStoreType(store_str.lower())
    except ValueError:
        logger.warning(f"Unknown vector store '{store_str}', falling back to ChromaDB")
        store_enum = VectorStoreType.CHROMADB
    
    store_class = _STORES[store_enum]
    store = store_class(collection_name=collection_name, **kwargs)
    
    if not store.is_available():
        logger.warning(f"{store_enum.value} not available, trying ChromaDB fallback...")
        if store_enum != VectorStoreType.CHROMADB:
            fallback = ChromaDBStore(collection_name=collection_name)
            if fallback.is_available():
                return fallback
    
    return store
