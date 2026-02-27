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


EMBEDDING_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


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
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set. Required for embedding generation.")
        client = OpenAI(api_key=api_key)
        text_preview = text[:50] + "..." if len(text) > 50 else text
        logger.debug(f"[EMBEDDER] Generating embedding for text: {text_preview}")
        response = client.embeddings.create(
            model=model,
            input=text
        )
        logger.debug(f"[EMBEDDER] Successfully generated embedding (dim={len(response.data[0].embedding)})")
        return response.data[0].embedding
    except Exception as e:
        logger.error(f"[EMBEDDER] Error generating embedding: {e}")
        raise


def batch_generate_embeddings(
    texts: List[str], 
    model: Optional[str] = None,
    batch_size: int = 100,
    max_failures: int = 5
) -> tuple[List[List[float]], List[int]]:
    """
    Generate embeddings for multiple texts in batches.
    
    Returns both embeddings and indices of failed texts (which should be skipped).
    
    Args:
        texts: List of texts to embed
        model: Embedding model to use
        batch_size: Number of texts to process at once
        max_failures: Maximum individual failures before aborting
        
    Returns:
        Tuple of (embeddings list, failed indices list)
    """
    if not model:
        model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    embeddings = []
    failed_indices = []
    failure_count = 0
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set. Required for embedding generation.")
    client = OpenAI(api_key=api_key)
    
    dim = EMBEDDING_DIMS.get(model, 1536)
    
    logger.info(f"[EMBEDDER] Starting batch embedding generation for {len(texts)} texts...")
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        logger.info(f"[EMBEDDER] Processing batch {batch_num}/{total_batches} ({len(batch)} texts)...")
        
        try:
            response = client.embeddings.create(
                model=model,
                input=batch
            )
            
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
            logger.info(f"[EMBEDDER] Batch {batch_num} completed successfully")
        except Exception as e:
            logger.error(f"[EMBEDDER] Batch {batch_num} failed: {e}")
            logger.info(f"[EMBEDDER] Falling back to individual generation for batch {batch_num}")
            
            for j, text in enumerate(batch):
                text_idx = i + j
                try:
                    emb = get_embedding(text, model)
                    embeddings.append(emb)
                except Exception as e2:
                    failure_count += 1
                    logger.error(f"[EMBEDDER] Failed to embed text at index {text_idx}: {e2}")
                    failed_indices.append(text_idx)
                    embeddings.append(None)
                    
                    if failure_count >= max_failures:
                        logger.error(f"[EMBEDDER] Too many failures ({failure_count}), aborting batch")
                        raise RuntimeError(f"Embedding generation aborted: {failure_count} failures exceeded max of {max_failures}")
    
    logger.info(f"[EMBEDDER] Completed batch embedding generation: {len(embeddings)} embeddings, {len(failed_indices)} failures")
    return embeddings, failed_indices


def upsert_chunks_with_embeddings(
    db_session: Session,
    chunk_rows: List[Dict[str, Any]]
) -> int:
    """
    Insert or update chunks with their embeddings.
    
    Skips chunks where embedding generation failed (instead of inserting zero vectors).
    
    Args:
        db_session: Database session
        chunk_rows: List of chunk dictionaries with text and metadata
        
    Returns:
        Number of chunks successfully upserted
    """
    if not chunk_rows:
        return 0
    
    rag_config = db_session.query(RAGConfig).first()
    if not rag_config:
        rag_config = RAGConfig(
            id=1,
            index_version=1,
            chunking_version=1,
            embedding_version=1
        )
        db_session.add(rag_config)
        db_session.flush()
    
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    texts = [chunk["text"] for chunk in chunk_rows]
    logger.info(f"[EMBEDDER] Preparing to generate embeddings for {len(texts)} chunks...")
    
    embeddings, failed_indices = batch_generate_embeddings(texts, embedding_model)
    
    failed_set = set(failed_indices)
    if failed_indices:
        logger.warning(f"[EMBEDDER] Skipping {len(failed_indices)} chunks with failed embeddings")
    
    logger.info(f"[EMBEDDER] Preparing chunks for database insertion...")
    chunks_to_insert = []
    
    for i, (chunk, embedding_vector) in enumerate(zip(chunk_rows, embeddings)):
        if i in failed_set or embedding_vector is None:
            logger.debug(f"[EMBEDDER] Skipping chunk {chunk['chunk_id']} due to embedding failure")
            continue
            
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
    
    if not chunks_to_insert:
        logger.warning("[EMBEDDER] No valid chunks to insert after filtering failed embeddings")
        return 0
    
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
    
    logger.info(f"[EMBEDDER] Successfully upserted {len(chunks_to_insert)} chunks with embeddings to database")
    return len(chunks_to_insert)
