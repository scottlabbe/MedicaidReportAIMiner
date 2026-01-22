"""Text chunking strategies for RAG"""

from typing import Generator, Dict, Any, List
import tiktoken
import logging

logger = logging.getLogger(__name__)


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
    Split text into overlapping chunks using tiktoken for accurate tokenization.
    
    Args:
        text: Text to split
        tokens_per_chunk: Target tokens per chunk
        overlap: Number of tokens to overlap between chunks
    
    Yields:
        String chunks
    """
    if not text:
        return
    
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    
    if len(tokens) == 0:
        return
    
    step = max(1, tokens_per_chunk - overlap)
    
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i:i + tokens_per_chunk]
        if chunk_tokens:
            yield enc.decode(chunk_tokens)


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


def merge_and_chunk_blocks(
    blocks: List[Dict[str, Any]],
    target_tokens: int = 400,
    overlap_tokens: int = 100,
    min_chunk_tokens: int = 100
) -> Generator[Dict[str, Any], None, None]:
    """
    Merge consecutive blocks until reaching target token count, then emit chunks.
    Preserves metadata (page, section, is_table) from constituent blocks.
    
    IMPORTANT: All blocks that should potentially be merged together MUST be passed
    in a single call. If blocks are passed separately, they cannot be merged.
    
    Args:
        blocks: List of block dictionaries with text, block_id, page, etc.
                ALL blocks must be passed together for proper merging!
        target_tokens: Target tokens per chunk (default 400)
        overlap_tokens: Overlap between chunks when splitting large blocks
        min_chunk_tokens: Minimum chunk size - small final chunks are merged (default 100)
        
    Yields:
        Chunk dictionaries ready for database insertion, each with token_count field
    """
    if not blocks:
        return
    
    non_empty_blocks = [b for b in blocks if b.get("text", "").strip()]
    logger.info(f"[CHUNKER] Starting merge_and_chunk_blocks with {len(non_empty_blocks)} non-empty blocks (target: {target_tokens}, min: {min_chunk_tokens} tokens)")
    
    if not non_empty_blocks:
        return
    
    all_chunks: List[Dict[str, Any]] = []
    
    merged_text = ""
    first_block_id = None
    first_page = None
    last_page = None
    first_section_id = None
    has_table = False
    report_pk = None
    chunk_counter = 0
    
    def emit_merged_content(text: str, block_id: str, page_start: int, page_end: int, 
                            section_id: str, rpk: int, is_table: bool, counter: int) -> List[Dict[str, Any]]:
        """Split merged text into chunks if needed"""
        if not text.strip():
            return []
        
        chunks = []
        token_count = count_tokens(text)
        
        if token_count <= target_tokens * 1.5:
            chunks.append({
                "chunk_id": f"{block_id}:merged:{counter:03d}",
                "report_pk": rpk,
                "block_id": block_id,
                "section_id": section_id,
                "page": page_start,
                "page_end": page_end,
                "text": text.strip(),
                "is_table": is_table,
                "token_count": token_count
            })
        else:
            for i, chunk_text in enumerate(iter_chunks(text, target_tokens, overlap_tokens)):
                chunk_tokens = count_tokens(chunk_text)
                chunks.append({
                    "chunk_id": f"{block_id}:merged:{counter + i:03d}",
                    "report_pk": rpk,
                    "block_id": block_id,
                    "section_id": section_id,
                    "page": page_start,
                    "page_end": page_end,
                    "text": chunk_text.strip(),
                    "is_table": is_table,
                    "token_count": chunk_tokens
                })
        return chunks
    
    for block in non_empty_blocks:
        block_text = block.get("text", "").strip()
        if not block_text:
            continue
        
        if report_pk is None:
            report_pk = block.get("report_pk")
        
        block_page = block.get("page", 1)
        
        if not merged_text:
            merged_text = block_text
            first_block_id = block.get("block_id")
            first_page = block_page
            last_page = block_page
            first_section_id = block.get("section_id")
            has_table = block.get("block_type") == "table"
        else:
            merged_text += "\n\n" + block_text
            last_page = max(last_page, block_page) if last_page else block_page
            if block.get("block_type") == "table":
                has_table = True
        
        current_tokens = count_tokens(merged_text)
        
        if current_tokens >= target_tokens:
            new_chunks = emit_merged_content(
                merged_text, first_block_id, first_page, last_page,
                first_section_id, report_pk, has_table, chunk_counter
            )
            chunk_counter += len(new_chunks)
            all_chunks.extend(new_chunks)
            
            merged_text = ""
            first_block_id = None
            first_page = None
            last_page = None
            first_section_id = None
            has_table = False
    
    if merged_text:
        new_chunks = emit_merged_content(
            merged_text, first_block_id, first_page, last_page,
            first_section_id, report_pk, has_table, chunk_counter
        )
        all_chunks.extend(new_chunks)
    
    if len(all_chunks) >= 2:
        last_chunk = all_chunks[-1]
        if last_chunk.get("token_count", 0) < min_chunk_tokens:
            prev_chunk = all_chunks[-2]
            merged_text = prev_chunk["text"] + "\n\n" + last_chunk["text"]
            prev_chunk["text"] = merged_text
            prev_chunk["token_count"] = count_tokens(merged_text)
            if last_chunk.get("page_end"):
                prev_chunk["page_end"] = last_chunk["page_end"]
            if last_chunk.get("is_table"):
                prev_chunk["is_table"] = True
            all_chunks = all_chunks[:-1]
            logger.info(f"[CHUNKER] Merged small final chunk ({last_chunk['token_count']} tokens) into previous")
    
    for chunk in all_chunks:
        yield chunk
    
    if all_chunks:
        token_counts = [c.get("token_count", 0) for c in all_chunks]
        avg_tokens = sum(token_counts) / len(token_counts)
        min_tokens = min(token_counts)
        max_tokens = max(token_counts)
        
        logger.info(f"[CHUNKER] Completed: {len(all_chunks)} chunks from {len(non_empty_blocks)} blocks")
        logger.info(f"[CHUNKER] Token stats - avg: {avg_tokens:.0f}, min: {min_tokens}, max: {max_tokens}")
    else:
        logger.warning("[CHUNKER] No chunks produced from blocks")
