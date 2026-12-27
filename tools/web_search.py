"""Web search tool using the ddgs package."""

import json
import os
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """Search the public web and return up to five result titles, URLs, and snippets."""
    query = query.strip()
    if not query:
        return json.dumps({"error": "Search error: query is empty."})
    try:
        from ddgs import DDGS
        from ddgs.exceptions import RatelimitException  
    except ImportError:
        try:
            from duckduckgo_search import DDGS
            from duckduckgo_search.exceptions import RatelimitException  
        except ImportError:
            return json.dumps({"error": "ddgs package is not installed. Run: pip install ddgs"})


    backends = "duckduckgo,grokipedia,startpage"
    try:
        results = DDGS(timeout=15).text(query, max_results=5, backend="auto")

        if not results:
            return json.dumps({"error": f"No search results found for: {query}"})

        formatted_results = []
        for result in results:
            title = result.get("title", "").strip()
            url = result.get("href", "").strip()
            snippet = result.get("body", "").strip()
            
            if not title or not url:
                continue
            
            formatted_results.append({
                "title": title,
                "url": url,
                "snippet": snippet or "(no snippet available)"
            })
        
        if not formatted_results:
            return json.dumps({"error": f"No valid search results found for: {query}"})
        
        # Return JSON with structured results
        return json.dumps({"results": formatted_results}, ensure_ascii=False, indent=2)
        
    except RatelimitException as exc:
        return json.dumps({"error": f"Rate limit reached, try again later: {exc}"})
    except Exception as exc:
        return json.dumps({"error": f"Search error: {exc}"})
