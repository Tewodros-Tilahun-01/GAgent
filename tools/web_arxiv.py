"""ArXiv search tool for the GAgent project."""

import json
from langchain_core.tools import tool


@tool
def arxiv_search(query: str) -> str:
    """Search arXiv for academic papers matching the query.

    Returns titles, authors, arXiv IDs, and summary snippets.
    Useful for answering questions about recent research, mathematical properties,
    or any topic with published papers.

    Args:
        query: Search query string (e.g. "quantum entanglement", "differential equations").

    Returns:
        JSON string with search results or an error message.
    """
    query = query.strip()
    if not query:
        return json.dumps({"error": "Search error: query is empty."})

    try:
        import urllib.parse
        import urllib.request
        import xml.etree.ElementTree as ET

        params = urllib.parse.urlencode({
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": 5,
            "sortBy": "relevance",
            "sortOrder": "descending",
        })
        url = f"http://export.arxiv.org/api/query?{params}"

        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read().decode("utf-8")

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(content)

        results = []
        for entry in root.findall("atom:entry", ns):
            id_el = entry.find("atom:id", ns)
            title_el = entry.find("atom:title", ns)
            summary_el = entry.find("atom:summary", ns)

            arxiv_id = id_el.text.strip().split("/abs/")[-1] if id_el is not None and id_el.text else None
            title = " ".join(title_el.text.split()) if title_el is not None and title_el.text else None
            summary = " ".join(summary_el.text.split()) if summary_el is not None and summary_el.text else ""

            authors = []
            for author in entry.findall("atom:author", ns):
                name_el = author.find("atom:name", ns)
                if name_el is not None and name_el.text:
                    authors.append(name_el.text.strip())

            if arxiv_id and title:
                results.append({
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "authors": authors[:5],
                    "summary": summary[:300] + "..." if len(summary) > 300 else summary,
                })

        if not results:
            return json.dumps({"error": f"No arXiv results found for: {query}"},
                              ensure_ascii=False, indent=2)

        return json.dumps({"results": results}, ensure_ascii=False, indent=2)

    except Exception as exc:
        return json.dumps({"error": f"ArXiv search error: {exc}"})
