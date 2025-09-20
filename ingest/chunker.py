"""Text chunking strategies for RAG"""

from typing import Generator, Dict, Any
import tiktoken


def count_tokens(text: str, model: str = "cl100k_base") -> int:
    """Count tokens in text using tiktoken"""
    enc = tiktoken.get_encoding(model)
    return len(enc.encode(text))


def iter_chunks(
    text: str, 
    tokens_per_chunk: int = 400, 
    overlap: int = 100
) -> Generator[str, None, None]:
    """
    Split text into overlapping chunks
    
    Args:
        text: Text to split
        tokens_per_chunk: Target tokens per chunk
        overlap: Number of tokens to overlap between chunks
    
    Yields:
        String chunks
    """
    if not text:
        return
    
    # Simple word-based splitting for now
    # TODO: Replace with tiktoken for more accurate tokenization
    words = text.split()
    
    if len(words) == 0:
        return
    
    step = max(1, tokens_per_chunk - overlap)
    
    for i in range(0, len(words), step):
        chunk_words = words[i:i + tokens_per_chunk]
        if chunk_words:
            yield " ".join(chunk_words)


def make_chunks_for_block(
    block: Dict[str, Any], 
    cfg: Dict[str, Any] = None
) -> Generator[Dict[str, Any], None, None]:
    """
    Create chunks from a block
    
    Args:
        block: Block dictionary with text, block_id, etc.
        cfg: Configuration dict with size and overlap settings
        
    Yields:
        Chunk dictionaries ready for database insertion
    """
    if cfg is None:
        cfg = {"size": 400, "overlap": 100}
    
    block_text = block.get("text", "")
    
    if not block_text:
        return
    
    for i, chunk_text in enumerate(iter_chunks(
        block_text, 
        cfg.get("size", 400), 
        cfg.get("overlap", 100)
    )):
        chunk_id = f"{block['block_id']}:{i:03d}"
        
        yield {
            "chunk_id": chunk_id,
            "report_pk": block["report_pk"],
            "block_id": block["block_id"],
            "section_id": block.get("section_id"),
            "page": block.get("page"),
            "text": chunk_text,
            "is_table": block.get("block_type") == "table"
        }