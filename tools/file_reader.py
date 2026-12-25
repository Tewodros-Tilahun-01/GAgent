"""Read normal text files downloaded for a task."""

from pathlib import Path

from langchain_core.tools import tool


MAX_FILE_CHARS = 20000


def _find_file(file_name: str) -> Path | None:
    requested_path = Path(file_name)
    if requested_path.exists():
        return requested_path
    for directory in (Path.cwd(), Path.cwd() / "attachments", Path.cwd() / "files"):
        candidate = directory / file_name
        if candidate.exists():
            return candidate
    return None


@tool
def file_reader(file_name: str) -> str:
    """Read a normal text file and return its contents."""
    file_path = _find_file(file_name)
    if file_path is None:
        return f"Error: File '{file_name}' not found."

    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: '{file_path}' is not a UTF-8 text file."
    except Exception as exc:
        return f"Error reading file '{file_path}': {exc}"

    if len(content) > MAX_FILE_CHARS:
        truncated = content[:MAX_FILE_CHARS]
        remaining = len(content) - MAX_FILE_CHARS
        return f"File: {file_path}\n{truncated}\n... (truncated; {remaining} more characters)"
    return f"File: {file_path}\n{content}"
