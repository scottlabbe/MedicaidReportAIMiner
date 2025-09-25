"""Embedding generation and storage for RAG"""

import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np
from openai import OpenAI
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from app import db
from models import Chunk, RAGConfig


logger = logging.getLogger(__name__)


def get_embedding(text: str, model: Optional[str] = None) -> List[float]:
    """
    Generate embedding for text using configured model
    
    Args:
        text: Text to embed
        model: Embedding model to use (defaults to env var)
        
    Returns:
        List of floats representing the embedding vector
    """
    if not model:
        model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    try:
        # Use OpenAI directly
        client = OpenAI()
        text_preview = text[:50] + "..." if len(text) > 50 else text
        print(f"[EMBEDDER] Generating embedding for text: {text_preview}")
        response = client.embeddings.create(
            model=model,
            input=text
        )
        print(f"[EMBEDDER] Successfully generated embedding (dim={len(response.data[0].embedding)})")
        return response.data[0].embedding
    except Exception as e:
        logger.error(f"Error generating embedding: {e}")
        print(f"[EMBEDDER] ERROR: Failed to generate embedding: {e}")
        raise


def batch_generate_embeddings(
    texts: List[str], 
    model: Optional[str] = None,
    batch_size: int = 100
) -> List[List[float]]:
    """
    Generate embeddings for multiple texts in batches
    
    Args:
        texts: List of texts to embed
        model: Embedding model to use
        batch_size: Number of texts to process at once
        
    Returns:
        List of embedding vectors
    """
    if not model:
        model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    embeddings = []
    client = OpenAI()
    
    print(f"[EMBEDDER] Starting batch embedding generation for {len(texts)} texts...")
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        print(f"[EMBEDDER] Processing batch {batch_num}/{total_batches} ({len(batch)} texts)...")
        
        try:
            # OpenAI supports batch embedding
            response = client.embeddings.create(
                model=model,
                input=batch
            )
            
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
            print(f"[EMBEDDER] Batch {batch_num} completed successfully")
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            print(f"[EMBEDDER] Batch {batch_num} failed, falling back to individual generation: {e}")
            # Generate individually as fallback
            for text in batch:
                try:
                    emb = get_embedding(text, model)
                    embeddings.append(emb)
                except Exception as e2:
                    logger.error(f"Error generating individual embedding: {e2}")
                    # Use zero vector as last resort
                    embeddings.append([0.0] * 1536)
    
    print(f"[EMBEDDER] Completed batch embedding generation: {len(embeddings)} embeddings created")
    return embeddings


def upsert_chunks_with_embeddings(
    db_session: Session,
    chunk_rows: List[Dict[str, Any]]
) -> int:
    """
    Insert or update chunks with their embeddings
    
    Args:
        db_session: Database session
        chunk_rows: List of chunk dictionaries with text and metadata
        
    Returns:
        Number of chunks upserted
    """
    if not chunk_rows:
        return 0
    
    # Get current RAG config for versioning
    rag_config = db_session.query(RAGConfig).first()
    if not rag_config:
        rag_config = RAGConfig(
            id=1,
            index_version=1,
            chunking_version=1,
            embedding_version=1
        )
        db_session.add(rag_config)
        db_session.commit()
    
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    # Extract texts for embedding
    texts = [chunk["text"] for chunk in chunk_rows]
    print(f"[EMBEDDER] Preparing to generate embeddings for {len(texts)} chunks...")
    
    # Generate embeddings in batches
    embeddings = batch_generate_embeddings(texts, embedding_model)
    
    # Prepare chunks for database insertion
    print(f"[EMBEDDER] Preparing chunks for database insertion...")
    chunks_to_insert = []
    for chunk, embedding_vector in zip(chunk_rows, embeddings):
        chunks_to_insert.append({
            "chunk_id": chunk["chunk_id"],
            "report_pk": chunk["report_pk"],
            "block_id": chunk.get("block_id"),
            "section_id": chunk.get("section_id"),
            "page": chunk.get("page"),
            "text": chunk["text"],
            "is_table": chunk.get("is_table", False),
            "chunking_version": rag_config.chunking_version,
            "embedding_model": embedding_model,
            "embedding_version": rag_config.embedding_version,
            "index_version": rag_config.index_version,
            "embedding": embedding_vector
        })
    
    # Use PostgreSQL's ON CONFLICT to handle upserts
    stmt = insert(Chunk).values(chunks_to_insert)
    stmt = stmt.on_conflict_do_update(
        index_elements=['chunk_id'],
        set_={
            'text': stmt.excluded.text,
            'embedding': stmt.excluded.embedding,
            'embedding_model': stmt.excluded.embedding_model,
            'embedding_version': stmt.excluded.embedding_version,
            'index_version': stmt.excluded.index_version
        }
    )
    
    db_session.execute(stmt)
    db_session.commit()
    
    logger.info(f"Upserted {len(chunks_to_insert)} chunks with embeddings")
    print(f"[EMBEDDER] Successfully upserted {len(chunks_to_insert)} chunks with embeddings to database")
    return len(chunks_to_insert)