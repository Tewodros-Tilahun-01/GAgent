"""Read text from PDF files downloaded for a task."""

from pathlib import Path

from langchain_core.tools import tool


MAX_PDF_CHARS = 30000


@tool
def pdf_reader(file_name: str) -> str:
    """Extract and return text from a PDF file."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return "Error: pypdf is not installed. Run: pip install pypdf"

    file_path = Path(file_name)
    if not file_path.exists():
        for directory in (Path.cwd(), Path.cwd() / "attachments", Path.cwd() / "files"):
            candidate = directory / file_name
            if candidate.exists():
                file_path = candidate
                break
        else:
            return f"Error: PDF file '{file_name}' not found."

    try:
        reader = PdfReader(str(file_path))
        page_text = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            page_text.append(f"--- Page {page_number} ---\n{text}")

        content = "\n\n".join(page_text)
        if len(content) > MAX_PDF_CHARS:
            remaining = len(content) - MAX_PDF_CHARS
            content = f"{content[:MAX_PDF_CHARS]}\n... (truncated; {remaining} more characters)"
        return f"PDF: {file_path}\n{content}"
    except Exception as exc:
        return f"Error reading PDF '{file_path}': {exc}"
