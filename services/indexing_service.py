"""Service for indexing book content into the vector database."""

from typing import Dict, Any, List
import asyncio
from services.cohere_service import CohereService
from vector_store.qdrant_client import QdrantVectorStore
from db.session import SessionLocal
from db.models import ChunkMetadata
from utils.chunking import chunk_text
from utils.logging import log_indexing_operation, logger
from utils.text_preprocessing import preprocess_book_content


async def index_book_content(book_content: str, book_metadata: Dict[str, str] = None) -> Dict[str, Any]:
    """
    Index book content into the vector database.

    Args:
        book_content: The raw text content of the book to index
        book_metadata: Optional metadata about the book (title, author, etc.)

    Returns:
        Dictionary containing indexing results
    """
    if book_metadata is None:
        book_metadata = {}

    logger.info(f"Starting indexing process for book: {book_metadata.get('title', 'Unknown Title')}")

    try:
        cohere_service = CohereService()
        vector_store = QdrantVectorStore()

        # Preprocess the book content
        logger.info("Preprocessing book content...")
        processed_content = preprocess_book_content(book_content)

        # Check if content is empty after preprocessing
        if not processed_content.strip():
            raise ValueError("Book content is empty after preprocessing")

        # Chunk the book content
        logger.info("Chunking book content...")
        chunks_with_tokens = chunk_text(processed_content, chunk_size=500, overlap=50)
        chunks = [chunk for chunk, token_count in chunks_with_tokens]

        logger.info(f"Content chunked into {len(chunks)} pieces")

        # Generate embeddings for all chunks
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        embeddings = cohere_service.generate_embeddings(chunks)
        logger.info(f"Generated embeddings for {len(embeddings)} chunks")

        # Prepare metadata for each chunk
        logger.info("Preparing metadata for each chunk...")
        metadata_list = []
        for i, (chunk, token_count) in enumerate(chunks_with_tokens):
            chunk_metadata = {
                "chunk_index": i,
                "token_count": token_count,
                "source_file": book_metadata.get("title", "unknown"),
                "section": book_metadata.get("section", "unknown"),
                "page_reference": book_metadata.get("page_reference", None)
            }
            metadata_list.append(chunk_metadata)

        # Store embeddings in Qdrant
        logger.info("Storing embeddings in Qdrant...")
        ids = vector_store.store_embeddings(chunks, embeddings, metadata_list)
        logger.info(f"Stored {len(ids)} embeddings in Qdrant")

        # Store chunk metadata in Neon Postgres
        logger.info("Storing chunk metadata in Postgres...")
        db = SessionLocal()
        try:
            # Ensure we don't exceed either the number of IDs or chunks
            num_items = min(len(ids), len(chunks_with_tokens))
            for i in range(num_items):
                chunk_id = ids[i]
                chunk, token_count = chunks_with_tokens[i]
                db_chunk = ChunkMetadata(
                    chunk_id=chunk_id,
                    chapter=book_metadata.get("chapter"),
                    section=book_metadata.get("section"),
                    page_reference=book_metadata.get("page_reference"),
                    token_count=token_count,
                    source_file=book_metadata.get("title", "unknown")
                )
                db.add(db_chunk)
            db.commit()
            logger.info(f"Committed {num_items} chunk metadata records to Postgres")
        except Exception as e:
            logger.error(f"Error storing metadata in Postgres: {str(e)}")
            db.rollback()
            raise e
        finally:
            db.close()

        # Log the indexing operation
        log_indexing_operation(
            chunks_count=len(chunks),
            book_title=book_metadata.get("title", "unknown"),
            metadata=book_metadata
        )

        logger.info(f"Indexing completed successfully for book: {book_metadata.get('title', 'Unknown Title')}")
        return {
            "success": True,
            "chunks_indexed": len(chunks),
            "message": f"Successfully indexed {len(chunks)} chunks"
        }
    except Exception as e:
        logger.error(f"Indexing failed with error: {str(e)}")
        raise e