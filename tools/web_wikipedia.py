"""Wikipedia search tool for the GAgent project."""

import json
from langchain_core.tools import tool


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia and return a summary of the top matching article.

    Args:
        query: Search query string (e.g. "NeXT Computer", "bird species").

    Returns:
        JSON string with the article title, URL, and extract, or an error message.
    """
    query = query.strip()
    if not query:
        return json.dumps({"error": "Search error: query is empty."})

    try:
        import urllib.parse
        import urllib.request

        # Step 1: search for the best matching page title
        search_params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 3,
        })
        search_url = f"https://en.wikipedia.org/w/api.php?{search_params}"
        req = urllib.request.Request(search_url, headers={"User-Agent": "GAgent/1.0 (educational)"})
        with urllib.request.urlopen(req, timeout=30) as response:
            search_data = json.loads(response.read().decode("utf-8"))

        search_results = search_data.get("query", {}).get("search", [])
        if not search_results:
            return json.dumps({"error": f"No Wikipedia results found for: {query}"},
                              ensure_ascii=False, indent=2)

        # Step 2: fetch the extract for the top hit
        top_title = search_results[0]["title"]
        extract_params = urllib.parse.urlencode({
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "titles": top_title,
            "format": "json",
            "redirects": 1,
        })
        extract_url = f"https://en.wikipedia.org/w/api.php?{extract_params}"
        req = urllib.request.Request(extract_url, headers={"User-Agent": "GAgent/1.0 (educational)"})
        with urllib.request.urlopen(req, timeout=30) as response:
            extract_data = json.loads(response.read().decode("utf-8"))

        pages = extract_data.get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        extract = page.get("extract", "")

        return json.dumps({
            "title": top_title,
            "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(top_title.replace(' ', '_'))}",
            "extract": extract[:12000] + "..." if len(extract) > 12000 else extract,
            "other_matches": [r["title"] for r in search_results[1:]],
        }, ensure_ascii=False, indent=2)

    except Exception as exc:
        return json.dumps({"error": f"Wikipedia search error: {exc}"})

