"""Download a task's attached file from the scoring API using its task_id."""

import os
from pathlib import Path

import requests
from langchain_core.tools import tool

DEFAULT_API_URL = os.getenv("SCORING_API_URL", "https://agents-course-unit4-scoring.hf.space")
ATTACHMENTS_DIR = Path(__file__).resolve().parent.parent / "attachments"

TEXT_EXTENSIONS = {".py", ".txt", ".csv", ".json", ".md", ".html", ".xml", ".yaml", ".yml", ".log"}


def _safe_task_id(task_id: str) -> str:
    """Keep the task_id usable as a filename."""
    return "".join(ch for ch in task_id.strip() if ch.isalnum() or ch in "-_.") or "attachment"


def _guess_extension(content_type: str | None, task_id: str) -> str:
    """Pick a file extension from the response content type."""
    mapping = {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
        "application/vnd.ms-excel": ".xls",
        "text/csv": ".csv",
        "text/plain": ".txt",
        "text/x-python": ".py",
        "application/x-python": ".py",
        "audio/mpeg": ".mp3",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "application/pdf": ".pdf",
    }
    if content_type:
        base = content_type.split(";")[0].strip().lower()
        if base in mapping:
            return mapping[base]
        if base.startswith("audio/"):
            return ".mp3"
        if base.startswith("image/"):
            return ".png"
    return ""


@tool
def download_attachment(task_id: str) -> str:
    """Download the file attached to a task from the scoring API.

    Use the task_id as the only source identifier whenever a question refers to an
    attachment (audio, image, spreadsheet, Python file, PDF, ...).

    Args:
        task_id: The task UUID for the question, e.g.
            '7bd855d8-463d-4ed5-93ca-5fe35145f733'.

    Returns:
        A message containing the local path of the downloaded file (plus a small
        preview for plain-text files), or an error message when no file exists.
    """
    task_id = (task_id or "").strip()
    if not task_id:
        return "Error: no task_id was provided, so the attachment cannot be downloaded."

    url = f"{DEFAULT_API_URL.rstrip('/')}/files/{task_id}"

    try:
        response = requests.get(url, timeout=60)
    except Exception as exc:
        return f"Error: could not reach {url}: {exc}"

    if response.status_code in {404, 204}:
        return f"No attachment found for task_id '{task_id}' (HTTP {response.status_code}). Answer from other sources."
    if response.status_code != 200:
        return f"Error: download failed with HTTP {response.status_code} for {url}."

    content = response.content
    if not content:
        return f"No attachment found for task_id '{task_id}' (empty response body)."

    # Prefer the extension from Content-Disposition if the API sends one.
    extension = ""
    disposition = response.headers.get("Content-Disposition", "")
    if "filename=" in disposition:
        name = disposition.split("filename=", 1)[1].strip().strip('";')
        extension = Path(name).suffix
    if not extension:
        extension = _guess_extension(response.headers.get("Content-Type"), task_id)

    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    file_path = ATTACHMENTS_DIR / f"{_safe_task_id(task_id)}{extension}"
    file_path.write_bytes(content)

    size_kb = len(content) / 1024
    lines = [
        f"Downloaded attachment for task_id '{task_id}'.",
        f"Local path: {file_path}",
        f"Size: {size_kb:.1f} KB",
    ]

    if extension in TEXT_EXTENSIONS:
        try:
            text = content.decode("utf-8", errors="replace")
            preview = text[:4000]
            lines.append("--- file content preview ---")
            lines.append(preview)
            if len(text) > len(preview):
                lines.append("... (truncated; use python_executor or read the path for the rest)")
        except Exception:
            pass
    elif extension in {".xlsx", ".xls"}:
        lines.append("Use xlsx_reader with this local path to read the spreadsheet.")
    elif extension == ".pdf":
        lines.append("Use pdf_reader with this local path to extract the PDF text.")
    elif extension in {".txt", ".csv", ".json", ".md", ".html", ".xml", ".yaml", ".yml", ".log"}:
        lines.append("Use file_reader with this local path to read the file.")
    elif extension in {".mp3", ".wav"}:
        lines.append("This is an audio file; no speech-to-text capability is available.")
    elif extension in {".png", ".jpg", ".jpeg"}:
        lines.append("This is an image; no vision capability is available.")

    return "\n".join(lines)
