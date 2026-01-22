"""Text chunking strategies for RAG"""

from typing import Generator, Dict, Any, List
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
    overlap_tokens: int = 100
) -> Generator[Dict[str, Any], None, None]:
    """
    Merge consecutive small blocks until reaching target token count, then chunk.
    
    This prevents tiny chunks (like headings) by combining them with following content
    until the combined text reaches the target size.
    
    Args:
        blocks: List of block dictionaries with text, block_id, page, etc.
        target_tokens: Target minimum tokens per chunk (default 400)
        overlap_tokens: Overlap between chunks when splitting large merged blocks
        
    Yields:
        Chunk dictionaries ready for database insertion
    """
    if not blocks:
        return
    
    merged_text = ""
    merged_block_ids = []
    first_block_id = None
    first_page = None
    first_section_id = None
    report_pk = None
    has_table = False
    chunk_counter = 0
    
    def emit_chunks(text: str, block_id: str, page: int, section_id: str, 
                    report_pk: int, is_table: bool, start_idx: int) -> Generator[Dict[str, Any], None, None]:
        """Emit one or more chunks from the accumulated text"""
        if not text.strip():
            return
        
        token_count = count_tokens(text)
        
        if token_count <= target_tokens:
            yield {
                "chunk_id": f"{block_id}:merged:{start_idx:03d}",
                "report_pk": report_pk,
                "block_id": block_id,
                "section_id": section_id,
                "page": page,
                "text": text.strip(),
                "is_table": is_table
            }
        else:
            for i, chunk_text in enumerate(iter_chunks(text, target_tokens, overlap_tokens)):
                yield {
                    "chunk_id": f"{block_id}:merged:{start_idx + i:03d}",
                    "report_pk": report_pk,
                    "block_id": block_id,
                    "section_id": section_id,
                    "page": page,
                    "text": chunk_text.strip(),
                    "is_table": is_table
                }
    
    for block in blocks:
        block_text = block.get("text", "")
        if not block_text:
            continue
        
        if report_pk is None:
            report_pk = block.get("report_pk")
        
        if not merged_text:
            merged_text = block_text
            first_block_id = block.get("block_id")
            first_page = block.get("page")
            first_section_id = block.get("section_id")
            has_table = block.get("block_type") == "table"
            merged_block_ids = [first_block_id]
        else:
            merged_text += "\n\n" + block_text
            merged_block_ids.append(block.get("block_id"))
            if block.get("block_type") == "table":
                has_table = True
        
        current_tokens = count_tokens(merged_text)
        if current_tokens >= target_tokens:
            for chunk in emit_chunks(merged_text, first_block_id, first_page, 
                                    first_section_id, report_pk, has_table, chunk_counter):
                chunk_counter += 1
                yield chunk
            
            merged_text = ""
            first_block_id = None
            first_page = None
            first_section_id = None
            has_table = False
            merged_block_ids = []
    
    if merged_text:
        for chunk in emit_chunks(merged_text, first_block_id, first_page, 
                                first_section_id, report_pk, has_table, chunk_counter):
            yield chunk
