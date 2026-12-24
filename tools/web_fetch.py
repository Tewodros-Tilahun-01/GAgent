"""Fetch a web page and return its readable text for the agent."""

from html.parser import HTMLParser
from urllib.parse import urlparse

import requests
from langchain_core.tools import tool


_MAX_RESPONSE_BYTES = 2_000_000
_MAX_TEXT_CHARS = 12_000
_SKIP_TAGS = {"head", "script", "style", "noscript", "svg", "template"}


class _ReadableTextParser(HTMLParser):
    """Collect visible text while dropping non-content markup sections."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif not self._skip_depth and tag in {"br", "p", "div", "li", "tr", "h1", "h2", "h3", "section", "article"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif not self._skip_depth and tag in {"p", "div", "li", "tr", "h1", "h2", "h3", "section", "article"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        lines = (" ".join(part.split()) for part in self.parts)
        return "\n".join(line for line in lines if line)


@tool
def web_fetch(url: str) -> str:
    """Fetch an HTTP or HTTPS webpage and return up to 12,000 characters of readable text."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "Error: provide a complete HTTP or HTTPS URL."

    try:
        with requests.get(
            url,
            headers={"User-Agent": "GAgent/1.0 (web page text fetcher)"},
            timeout=(5, 20),
            stream=True,
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if content_type and not any(kind in content_type for kind in ("text/html", "application/xhtml+xml", "text/plain")):
                return f"Error: URL returned unsupported content type: {content_type}."

            chunks: list[bytes] = []
            byte_count = 0
            for chunk in response.iter_content(chunk_size=16_384):
                if not chunk:
                    continue
                remaining = _MAX_RESPONSE_BYTES - byte_count
                chunks.append(chunk[:remaining])
                byte_count += min(len(chunk), remaining)
                if byte_count >= _MAX_RESPONSE_BYTES:
                    break

            raw = b"".join(chunks)
            encoding = response.encoding or "utf-8"
            source = raw.decode(encoding, errors="replace")

        parser = _ReadableTextParser()
        parser.feed(source)
        text = parser.text()
        if not text:
            return "The page was fetched successfully, but no readable text was found."
        if len(text) > _MAX_TEXT_CHARS:
            text = text[:_MAX_TEXT_CHARS] + "\n[Page text truncated.]"
        return f"URL: {url}\n\n{text}"
    except requests.RequestException as exc:
        return f"Error fetching {url}: {exc}"
    except (LookupError, UnicodeError) as exc:
        return f"Error decoding the response from {url}: {exc}"
