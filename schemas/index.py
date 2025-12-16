"""Index schema."""

from pydantic import BaseModel
from typing import Optional


class BookChunkInfo(BaseModel):
    """Info about an indexed book chunk."""
    chunk_index: int
    token_count: int
    source_section: Optional[str] = None
    page_number: Optional[int] = None
