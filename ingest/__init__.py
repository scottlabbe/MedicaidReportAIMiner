"""PDF ingestion and RAG processing modules"""

from .hashing import sha256_bytes, sha256_file, report_id_from_content_hash
from .link_reports import get_or_link_report_pk
from .chunker import iter_chunks, make_chunks_for_block
from .embedder import get_embedding, upsert_chunks_with_embeddings

__all__ = [
    'sha256_bytes',
    'sha256_file', 
    'report_id_from_content_hash',
    'get_or_link_report_pk',
    'iter_chunks',
    'make_chunks_for_block',
    'get_embedding',
    'upsert_chunks_with_embeddings'
]