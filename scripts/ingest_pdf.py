"""Script to ingest the NG12 PDF and build the vector index."""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.vector_store import PDFIngester, ChromaVectorStore, download_ng12_pdf
from app.config import settings


def main():
    """Main function to ingest PDF and build vector index."""
    print("=" * 60)
    print("NG12 Guideline PDF Ingestion")
    print("=" * 60)

    # Initialize components
    ingester = PDFIngester(
        chunk_size=1000,
        chunk_overlap=200,
    )

    vector_store = ChromaVectorStore()

    # Check if PDF exists
    pdf_path = settings.pdf_dir / "ng12_guideline.pdf"

    if not pdf_path.exists():
        print(f"\nPDF not found at: {pdf_path}")
        print("\nPlease download the NG12 guideline PDF from:")
        print("https://www.nice.org.uk/guidance/ng12/resources/suspected-cancer-recognition-and-referral-pdf-")
        print(f"\nSave it as: {pdf_path}")
        print("\nOr place your PDF in the data/pdfs/ directory as 'ng12_guideline.pdf'")

        # Try to download automatically
        response = input("\nWould you like to try automatic download? (y/n): ")
        if response.lower() == 'y':
            print("Attempting to download PDF...")
            success = download_ng12_pdf(pdf_path)
            if not success:
                print("Automatic download failed. Please download manually.")
                return
        else:
            return

    print(f"\nProcessing PDF: {pdf_path}")

    # Extract and chunk the PDF
    print("Extracting text and creating chunks...")
    chunks = ingester.ingest_pdf(pdf_path)
    print(f"Created {len(chunks)} chunks")

    # Show sample chunk
    if chunks:
        print("\nSample chunk:")
        print(f"  Content: {chunks[0]['content'][:150]}...")
        print(f"  Page: {chunks[0]['metadata']['page']}")
        print(f"  Chunk ID: {chunks[0]['metadata']['chunk_id']}")

    # Add to vector store
    print("\nAdding chunks to vector store...")
    print("This may take several minutes depending on the PDF size...")

    try:
        vector_store.add_documents(chunks)
        print("\n✓ Successfully added all chunks to vector store")
    except Exception as e:
        print(f"\n✗ Error adding chunks: {e}")
        print("\nTip: Make sure you have set GOOGLE_APPLICATION_CREDENTIALS")
        print("and your Vertex AI API is accessible.")
        return

    # Show stats
    stats = vector_store.get_collection_stats()
    print("\n" + "=" * 60)
    print("Vector Store Statistics")
    print("=" * 60)
    print(f"Collection: {stats['name']}")
    print(f"Document count: {stats['count']}")
    print(f"Persist directory: {stats['persist_directory']}")
    print("=" * 60)

    # Test search
    print("\nTesting search functionality...")
    test_query = "lung cancer symptoms urgent referral"
    print(f"Query: '{test_query}'")
    results = vector_store.search(test_query, n_results=3)

    print(f"\nFound {len(results)} results:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['metadata']['chunk_id']}")
        print(f"   Page: {result['metadata']['page']}")
        print(f"   Content: {result['content'][:150]}...")

    print("\n✓ Ingestion complete!")


if __name__ == "__main__":
    main()
