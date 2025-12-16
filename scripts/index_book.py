#!/usr/bin/env python3
"""Script to index a book into the RAG system."""

import sys
import argparse
from pathlib import Path
import asyncio

# Add the project root to the path to import app modules
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from services.indexing_service import index_book_content


def load_book_content(file_path: str) -> str:
    """
    Load book content from a file.

    Args:
        file_path: Path to the book file

    Returns:
        The content of the book as a string
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def main():
    parser = argparse.ArgumentParser(description='Index a book into the RAG system')
    parser.add_argument('book_path', help='Path to the book file to index')
    parser.add_argument('--title', help='Title of the book', default='Unknown Title')
    parser.add_argument('--author', help='Author of the book', default='Unknown Author')
    parser.add_argument('--reset', help='Reset the vector store before indexing', action='store_true')

    args = parser.parse_args()

    # Validate file exists
    if not Path(args.book_path).exists():
        print(f"Error: File {args.book_path} does not exist")
        sys.exit(1)

    print(f"Loading book from: {args.book_path}")
    book_content = load_book_content(args.book_path)
    print(f"Book content length: {len(book_content)} characters")

    # Prepare book metadata
    book_metadata = {
        "title": args.title,
        "author": args.author
    }

    print("Starting indexing process...")
    try:
        # Run the async indexing function
        result = asyncio.run(index_book_content(book_content, book_metadata))

        if result["success"]:
            print(f"✅ Successfully indexed {result['chunks_indexed']} chunks")
            print(f"📊 {result['message']}")
        else:
            print(f"❌ Indexing failed: {result.get('error', 'Unknown error')}")
            sys.exit(1)

    except Exception as e:
        print(f"❌ Error during indexing: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()