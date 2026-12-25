"""Fetch a web page and return its readable main text, with paging and in-page search."""

from functools import lru_cache
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

_MAX_RESPONSE_BYTES = 5_000_000
_PAGE_CHARS = 12_000
_FIND_BEFORE = 1_500

# Markup that is never page content.
_JUNK = (
    "script, style, noscript, svg, template, iframe, nav, button, select, "
    "[role=navigation], .mt-breadcrumbs, .elm-nav"
)
# Likely main-content containers, most specific first.
_MAIN = (
    "section.mt-content-container",
    "#mt-content-container",
    "#mw-content-text",
    "main",
    "[role=main]",
    "article",
    "body",
)
_BLOCKS = [
    "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
    "section", "article", "table", "ul", "ol", "dt", "dd", "pre", "blockquote",
]


def _extract(html: bytes | str, encoding: str | None = None) -> str:
    """Return the readable text of the page's main content."""
    soup = BeautifulSoup(
        html, "html.parser",
        from_encoding=encoding if isinstance(html, bytes) else None,
    )
    for node in soup.select(_JUNK):
        node.extract()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(_BLOCKS):
        block.insert_before("\n")
        block.append("\n")
    for cell in soup.find_all(["td", "th"]):
        cell.append(" ")

    root = soup
    for selector in _MAIN:
        node = soup.select_one(selector)
        if node and len(node.get_text(strip=True)) >= 200:
            root = node
            break

    lines = (" ".join(line.split()) for line in root.get_text().split("\n"))
    return "\n".join(line for line in lines if line)


@lru_cache(maxsize=32)
def _download(url: str) -> str:
    """Download once per URL so paging and searching don't re-request it."""
    with requests.get(
        url,
        headers={"User-Agent": "GAgent/1.0 (web page text fetcher)"},
        timeout=(5, 20),
        stream=True,
    ) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        allowed = ("text/html", "application/xhtml+xml", "text/plain")
        if content_type and not any(kind in content_type for kind in allowed):
            raise ValueError(f"unsupported content type: {content_type}")

        raw = bytearray()
        for chunk in response.iter_content(chunk_size=16_384):
            raw.extend(chunk)
            if len(raw) >= _MAX_RESPONSE_BYTES:
                break
        data = bytes(raw[:_MAX_RESPONSE_BYTES])
        # requests guesses Latin-1 when no charset is sent, so only trust an explicit one.
        encoding = response.encoding if "charset=" in content_type else None

    if "text/plain" in content_type:
        return data.decode(encoding or "utf-8", errors="replace")
    return _extract(data, encoding)


@tool
def web_fetch(url: str, offset: int = 0, find: str = "") -> str:
    """Read a webpage, 12,000 characters at a time.

    Args:
        url: Exact HTTP or HTTPS URL returned by a search tool.
        offset: Character position to start from. Use the value given in a
            truncation notice to read the next part.
        find: Word or short phrase to jump to (case-insensitive), searching
            from offset. Use it on long pages when you know what to look for.
    """
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "Error: provide a complete HTTP or HTTPS URL."

    try:
        text = _download(url)
    except (requests.RequestException, ValueError, LookupError) as exc:
        return f"Error fetching {url}: {exc}"

    if not text:
        return "No readable text found. The page may need JavaScript; try another source."

    total = len(text)
    start = max(offset, 0)
    note = ""
    if find:
        hit = text.lower().find(find.lower(), start)
        if hit == -1:
            return (
                f"'{find}' not found from offset {start} (page has {total} characters). "
                "Try a shorter word, or read the page without 'find'."
            )
        start = max(hit - _FIND_BEFORE, 0)
        note = f"\nMatch at offset {hit}. To find the next one, use offset={hit + 1}."
    if start >= total:
        return f"Offset {start} is past the end of the page ({total} characters)."

    end = min(start + _PAGE_CHARS, total)
    result = f"URL: {url}\nCharacters {start}-{end} of {total}{note}\n\n{text[start:end]}"
    if end < total:
        result += f"\n\n[Truncated. Call web_fetch again with offset={end} for more.]"
    return result