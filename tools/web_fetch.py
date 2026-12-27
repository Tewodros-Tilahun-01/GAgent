"""Fetch a web page and return its readable main text, with paging and in-page search."""

from functools import lru_cache
import re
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
def web_fetch(url: str, offset: int = 0, find: str = "", position: str = "first") -> str:
    """Read a webpage, 12,000 characters at a time.

    Args:
        url: Exact HTTP or HTTPS URL returned by a search tool.
        offset: Character position to start from. Use the value given in a
            truncation notice to read the next part.
        find: One or more literal words or phrases, separated by commas.
            Matches are case-insensitive and searched forward from offset. Use this
            on long pages to jump to any likely wording in the relevant passage.
        position: Where to start reading: "first" (default) starts from the beginning,
            "last" starts from the end (useful for conclusions, latest updates, etc.).
            When position="last" and offset=0, returns the last 12,000 characters.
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
    
    # Handle position="last" - start from the end
    if position == "last" and offset == 0:
        start = max(total - _PAGE_CHARS, 0)
    else:
        start = max(offset, 0)
    
    note = ""
    
    if find:
        terms = [term.strip() for term in find.split(",") if term.strip()]
        if not terms:
            return "Error: find must contain at least one non-empty word or phrase."
        # Treat terms literally; sort longer terms first so a shorter prefix
        # does not mask a more informative alternative at the same position.
        pattern = "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
        
        # Always search forwards from start position
        matches = list(re.finditer(pattern, text[start:], flags=re.IGNORECASE))
        if not matches:
            return (
                f"None of {terms!r} found from offset {start} (page has {total} characters). "
                "Try a shorter term, or read the page without 'find'."
            )
        
        hit_offsets = [start + match.start() for match in matches]
        hit_terms = [match.group() for match in matches]
        start = max(hit_offsets[0] - _FIND_BEFORE, 0)
        
        listed = ", ".join(
            f"{term!r} at {pos}"
            for term, pos in zip(hit_terms[:10], hit_offsets[:10])
        )
        if len(hit_offsets) > 10:
            listed += f", and {len(hit_offsets) - 10} more matches"
        note = f"\nMatches (first 10): {listed}. To continue, use offset={hit_offsets[0] + 1}."
    
    if start >= total:
        return f"Offset {start} is past the end of the page ({total} characters)."

    end = min(start + _PAGE_CHARS, total)
    position_note = " (from end)" if position == "last" and offset == 0 and not find else ""
    result = f"URL: {url}\nCharacters {start}-{end} of {total}{position_note}{note}\n\n{text[start:end]}"
    if end < total:
        result += f"\n\n[Truncated. Call web_fetch again with offset={end} for more.]"
    elif start > 0:
        result += f"\n\n[End of page reached.]"
    return result
