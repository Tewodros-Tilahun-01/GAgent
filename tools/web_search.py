"""Small, API-key-free web search tool backed by DuckDuckGo HTML results."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urlparse

import requests
from langchain_core.tools import tool


class _DuckDuckGoResults(HTMLParser):
    """Extract result links and snippets without requiring an HTML dependency."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._active_title: dict[str, str] | None = None
        self._active_snippet: dict[str, str] | None = None

    @staticmethod
    def _classes(attrs: list[tuple[str, str | None]]) -> set[str]:
        return set(dict(attrs).get("class", "").split())

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = self._classes(attrs)
        attributes = dict(attrs)
        if tag == "a" and "result__a" in classes:
            self._active_title = {
                "url": attributes.get("href") or "",
                "title": "",
            }
            self.results.append(self._active_title)
        elif "result__snippet" in classes and self.results:
            self._active_snippet = self.results[-1]
            self._active_snippet["snippet"] = ""

    def handle_data(self, data: str) -> None:
        if self._active_title is not None:
            self._active_title["title"] += data
        elif self._active_snippet is not None:
            self._active_snippet["snippet"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._active_title = None
        elif tag in {"div", "td"}:
            self._active_snippet = None


@tool
def web_search(query: str) -> str:
    """Search the public web and return up to five result titles, URLs, and snippets."""
    query = query.strip()
    if not query:
        return "Search error: query is empty."

    try:
        response = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (compatible; GAgent/1.0)"},
            timeout=15,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"Search error: could not reach the search service ({exc})."

    parser = _DuckDuckGoResults()
    parser.feed(response.text)
    results = [
        result
        for result in parser.results
        if result.get("title", "").strip() and urlparse(result.get("url", "")).scheme in {"http", "https"}
    ][:5]
    if not results:
        return f"No search results found for: {query}"

    formatted: list[str] = []
    for index, result in enumerate(results, start=1):
        title = " ".join(result.get("title", "").split())
        snippet = " ".join(result.get("snippet", "").split())
        formatted.append(f"{index}. {title}\nURL: {result['url']}\nSnippet: {snippet or '(no snippet available)'}")
    return "\n\n".join(formatted)

