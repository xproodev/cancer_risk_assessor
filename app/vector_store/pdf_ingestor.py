"""PDF ingestion and processing for NG12 guidelines."""
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings


class PDFIngester:
    """Ingests and processes PDF documents for RAG."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """
        Initialize the PDF ingester.

        Args:
            chunk_size: Target token budget for Docling semantic chunks
            chunk_overlap: Retained for backwards compatibility (unused by Docling)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._converter = None
        self._chunker = None
        self.pdf_dir = settings.pdf_dir
        self.pdf_dir.mkdir(parents=True, exist_ok=True)

    def _get_docling_components(self):
        """Lazily initialize Docling converter/chunker."""
        if self._converter is not None and self._chunker is not None:
            return self._converter, self._chunker

        try:
            from docling.document_converter import DocumentConverter
            from docling.chunking import HybridChunker
        except ImportError as exc:
            raise ImportError(
                "Docling is required for semantic chunking. "
                "Install it with: pip install docling transformers"
            ) from exc

        self._converter = DocumentConverter()
        self._chunker = HybridChunker(max_tokens=self.chunk_size)
        return self._converter, self._chunker

    def extract_text_from_pdf(self, pdf_path: Path) -> List[Dict]:
        """
        Extract text from a PDF file and split into semantic chunks.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of document chunks with metadata
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        converter, chunker = self._get_docling_components()
        conversion_result = converter.convert(source=str(pdf_path))
        document = conversion_result.document

        pages = getattr(document, "pages", None)
        total_pages = len(pages) if pages is not None else 0
        chunks = []

        for chunk_idx, chunk in enumerate(chunker.chunk(dl_doc=document)):
            content = chunker.contextualize(chunk=chunk).strip()
            if not content:
                continue

            page_num = self._extract_page_number(chunk)

            # Create a unique chunk ID
            chunk_id = self._create_chunk_id(pdf_path, page_num, chunk_idx)

            chunks.append({
                "content": content,
                "metadata": {
                    "source": str(pdf_path.name),
                    "page": page_num if page_num is not None else 0,
                    "chunk_id": chunk_id,
                    "total_pages": total_pages,
                }
            })

        return chunks

    def _extract_page_number(self, chunk: Any) -> Optional[int]:
        """Best-effort extraction of page number from Docling chunk metadata."""
        meta = getattr(chunk, "meta", None)
        if meta is None:
            return None

        # Most Docling chunk types keep source items on meta.doc_items.
        doc_items = getattr(meta, "doc_items", None)
        if doc_items is None and isinstance(meta, dict):
            doc_items = meta.get("doc_items")

        for item in doc_items or []:
            prov_entries = getattr(item, "prov", None)
            if prov_entries is None and isinstance(item, dict):
                prov_entries = item.get("prov")

            for prov in prov_entries or []:
                page_no = getattr(prov, "page_no", None)
                if page_no is None and isinstance(prov, dict):
                    page_no = prov.get("page_no")
                if isinstance(page_no, int):
                    return page_no

        # Fallback in case page number is present directly on chunk meta.
        page_no = getattr(meta, "page_no", None)
        if isinstance(page_no, int):
            return page_no
        if isinstance(meta, dict):
            page_no = meta.get("page_no")
            if isinstance(page_no, int):
                return page_no

        return None

    def _create_chunk_id(
        self,
        pdf_path: Path,
        page_num: Optional[int],
        chunk_idx: int
    ) -> str:
        """Create a unique chunk identifier."""
        # Create a stable ID based on PDF name, page, and chunk index
        pdf_stem = pdf_path.stem.lower().replace(" ", "_").replace("-", "_")
        page_part = page_num if isinstance(page_num, int) and page_num > 0 else 0
        return f"{pdf_stem}_p{page_part:04d}_c{chunk_idx:03d}"

    def ingest_pdf(self, pdf_path: Path) -> List[Dict]:
        """
        Main method to ingest a PDF document.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of document chunks ready for embedding
        """
        return self.extract_text_from_pdf(pdf_path)

    def get_pdf_path(self, filename: str = "ng12_guideline.pdf") -> Path:
        """Get the full path for a PDF file."""
        return self.pdf_dir / filename


def download_ng12_pdf(output_path: Path) -> bool:
    """
    Download the NG12 guideline PDF from NICE.

    Note: This function requires the URL to be accessible.
    In practice, you may need to download the PDF manually from:
    https://www.nice.org.uk/guidance/ng12/resources/suspected-cancer-recognition-and-referral-pdf-

    Args:
        output_path: Where to save the downloaded PDF

    Returns:
        True if successful, False otherwise
    """
    import requests

    # The NICE NG12 PDF URL (may require navigation through their website)
    url = "https://www.nice.org.uk/guidance/ng12/resources/suspected-cancer-recognition-and-referral-pdf-"

    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'wb') as f:
                f.write(response.content)
            return True
        else:
            print(f"Failed to download PDF. Status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"Error downloading PDF: {e}")
        return False
