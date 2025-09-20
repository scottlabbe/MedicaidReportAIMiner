"""File and content hashing utilities for deduplication"""

import hashlib
import io
from typing import BinaryIO, Union


def sha256_bytes(b: bytes) -> str:
    """Generate SHA256 hash from bytes"""
    return hashlib.sha256(b).hexdigest()


def sha256_file(file_obj: Union[str, BinaryIO]) -> str:
    """Generate SHA256 hash from file path or file object"""
    h = hashlib.sha256()
    
    if isinstance(file_obj, str):
        # File path provided
        with open(file_obj, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
    else:
        # File object provided
        file_obj.seek(0)
        for chunk in iter(lambda: file_obj.read(1 << 20), b''):
            h.update(chunk)
        file_obj.seek(0)  # Reset to beginning
    
    return h.hexdigest()


def report_id_from_content_hash(h: str) -> str:
    """Generate report ID from content hash (first 16 chars)"""
    return h[:16]