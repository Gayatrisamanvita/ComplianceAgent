"""
Knowledge Base - RAG implementation using ChromaDB.
"""
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

# Fix PyTorch 2.x meta tensor issues
os.environ["TORCH_COMPILE_BACKEND"] = "eager"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    import torch
    # Disable torch.compile for compatibility
    if hasattr(torch, '_dynamo'):
        torch._dynamo.config.suppress_errors = True
except:
    pass

from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Try new import first, fallback to old
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

import sys
sys.path.append('..')
from config import KNOWLEDGE_DIR, CHROMA_PERSIST_DIR, CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """RAG Knowledge Base for compliance regulations."""
    
    def __init__(self, persist_dir: Path = CHROMA_PERSIST_DIR):
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize embeddings with PyTorch 2.x compatibility
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={
                    'device': 'cpu',
                    'trust_remote_code': True
                },
                encode_kwargs={'normalize_embeddings': True}
            )
        except Exception as e:
            logger.warning(f"Failed to initialize embeddings with kwargs: {e}")
            try:
                # Fallback: simpler initialization
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            except Exception as e2:
                logger.error(f"Embeddings initialization failed: {e2}")
                self.embeddings = None  # Allow to continue without RAG
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # Collections for each framework
        self.collections: Dict[str, Chroma] = {}
    
    def load_knowledge_base(self, framework: str) -> Optional[Chroma]:
        """Load or create a knowledge base for a framework."""
        framework_dir = KNOWLEDGE_DIR / framework.lower()
        collection_name = f"compliance_{framework.lower()}"
        persist_path = self.persist_dir / collection_name
        
        # Try to load existing collection
        if persist_path.exists():
            try:
                collection = Chroma(
                    collection_name=collection_name,
                    embedding_function=self.embeddings,
                    persist_directory=str(persist_path)
                )
                self.collections[framework] = collection
                return collection
            except Exception as e:
                logger.warning(f"Could not load collection {collection_name}: {e}")
        
        # Create new collection from documents
        if framework_dir.exists():
            return self._create_collection(framework, framework_dir)
        
        return None
    
    def _create_collection(self, framework: str, doc_dir: Path) -> Optional[Chroma]:
        """Create a new vector collection from documents."""
        documents = []
        
        # Load all documents from the framework directory
        for file_path in doc_dir.glob("**/*"):
            if file_path.suffix.lower() == ".txt":
                try:
                    loader = TextLoader(str(file_path))
                    documents.extend(loader.load())
                except Exception as e:
                    logger.warning(f"Error loading {file_path}: {e}")
            elif file_path.suffix.lower() == ".pdf":
                try:
                    loader = PyMuPDFLoader(str(file_path))
                    documents.extend(loader.load())
                except Exception as e:
                    logger.warning(f"Error loading {file_path}: {e}")
        
        if not documents:
            logger.warning(f"No documents found for {framework}")
            return None
        
        # Split documents
        splits = self.text_splitter.split_documents(documents)
        
        # Create collection
        collection_name = f"compliance_{framework.lower()}"
        persist_path = self.persist_dir / collection_name
        
        collection = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            collection_name=collection_name,
            persist_directory=str(persist_path)
        )
        
        self.collections[framework] = collection
        logger.info(f"Created collection for {framework} with {len(splits)} chunks")
        
        return collection
    
    def query(self, framework: str, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Query the knowledge base for relevant context."""
        if framework not in self.collections:
            self.load_knowledge_base(framework)
        
        collection = self.collections.get(framework)
        if not collection:
            return []
        
        try:
            results = collection.similarity_search_with_score(query, k=k)
            return [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                }
                for doc, score in results
            ]
        except Exception as e:
            logger.error(f"Query error for {framework}: {e}")
            return []
    
    def add_document(self, framework: str, content: str, metadata: Dict = None):
        """Add a document to the knowledge base."""
        if framework not in self.collections:
            self.load_knowledge_base(framework)
        
        collection = self.collections.get(framework)
        if not collection:
            # Create new collection
            collection_name = f"compliance_{framework.lower()}"
            persist_path = self.persist_dir / collection_name
            collection = Chroma(
                collection_name=collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(persist_path)
            )
            self.collections[framework] = collection
        
        # Split and add
        from langchain_core.documents import Document
        doc = Document(page_content=content, metadata=metadata or {})
        splits = self.text_splitter.split_documents([doc])
        collection.add_documents(splits)
    
    def get_available_frameworks(self) -> List[str]:
        """
        Get list of all frameworks with knowledge bases.
        Includes both file-based and ChromaDB-based collections.
        """
        frameworks = set()
        
        # Check file-based knowledge directories
        if KNOWLEDGE_DIR.exists():
            for dir_path in KNOWLEDGE_DIR.iterdir():
                if dir_path.is_dir():
                    frameworks.add(dir_path.name.upper())
        
        # Check ChromaDB collections
        if self.persist_dir.exists():
            for dir_path in self.persist_dir.iterdir():
                if dir_path.is_dir() and dir_path.name.startswith("compliance_"):
                    framework_name = dir_path.name.replace("compliance_", "").upper()
                    frameworks.add(framework_name)
        
        return sorted(list(frameworks))
    
    def has_knowledge_base(self, framework: str) -> bool:
        """Check if a knowledge base exists for a framework."""
        framework_lower = framework.lower().strip()
        
        # Check file-based
        framework_dir = KNOWLEDGE_DIR / framework_lower
        if framework_dir.exists():
            return True
        
        # Check ChromaDB
        collection_name = f"compliance_{framework_lower}"
        persist_path = self.persist_dir / collection_name
        if persist_path.exists():
            return True
        
        # Check in-memory collections
        if framework in self.collections or framework.upper() in self.collections:
            return True
        
        return False
    
    def create_framework_from_content(
        self, 
        framework: str, 
        content: str, 
        source_url: str = None,
        additional_metadata: Dict = None
    ) -> bool:
        """
        Create a new knowledge base for a framework from scraped/provided content.
        
        Args:
            framework: Name of the compliance framework
            content: The rules/regulations content to store
            source_url: URL where content was sourced from
            additional_metadata: Extra metadata to attach to documents
            
        Returns:
            True if successful, False otherwise
        """
        try:
            framework_clean = framework.lower().strip().replace(" ", "_")
            collection_name = f"compliance_{framework_clean}"
            persist_path = self.persist_dir / collection_name
            
            # Create metadata
            metadata = {
                "framework": framework,
                "source_url": source_url or "unknown",
                "content_type": "scraped_rulebook"
            }
            if additional_metadata:
                metadata.update(additional_metadata)
            
            # Create document and split
            from langchain_core.documents import Document
            doc = Document(page_content=content, metadata=metadata)
            splits = self.text_splitter.split_documents([doc])
            
            if not splits:
                logger.warning(f"No chunks created for {framework}")
                return False
            
            # Create collection
            collection = Chroma.from_documents(
                documents=splits,
                embedding=self.embeddings,
                collection_name=collection_name,
                persist_directory=str(persist_path)
            )
            
            self.collections[framework] = collection
            logger.info(f"Created knowledge base for {framework} with {len(splits)} chunks from scraped content")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to create knowledge base for {framework}: {e}")
            return False
    
    def get_framework_context(
        self, 
        framework: str, 
        queries: List[str] = None,
        max_results: int = 10
    ) -> str:
        """
        Get comprehensive context for a framework by running multiple queries.
        
        Args:
            framework: Framework to query
            queries: List of queries to run (defaults to general compliance queries)
            max_results: Maximum results per query
            
        Returns:
            Combined context string
        """
        if queries is None:
            queries = [
                "key requirements and compliance checklist",
                "common violations and penalties",
                "documentation requirements",
                "implementation guidelines"
            ]
        
        all_context = []
        seen_content = set()
        
        for query in queries:
            results = self.query(framework, query, k=max_results // len(queries))
            for r in results:
                content = r.get("content", "")
                # Deduplicate
                content_hash = hash(content[:100])
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    all_context.append(content)
        
        return "\n\n".join(all_context)
    
    def delete_framework(self, framework: str) -> bool:
        """
        Delete a framework's knowledge base.
        
        Args:
            framework: Framework to delete
            
        Returns:
            True if deleted, False otherwise
        """
        try:
            framework_clean = framework.lower().strip().replace(" ", "_")
            collection_name = f"compliance_{framework_clean}"
            persist_path = self.persist_dir / collection_name
            
            # Remove from in-memory collections
            if framework in self.collections:
                del self.collections[framework]
            if framework.upper() in self.collections:
                del self.collections[framework.upper()]
            
            # Delete from disk
            if persist_path.exists():
                import shutil
                shutil.rmtree(persist_path)
                logger.info(f"Deleted knowledge base for {framework}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to delete knowledge base for {framework}: {e}")
            return False

