from __future__ import annotations

import urllib.parse
from typing import Dict, List

import requests


DUCKDUCKGO_API = "https://api.duckduckgo.com/"


def search_web(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    params = {
        "q": query,
        "format": "json",
        "no_html": 1,
        "skip_disambig": 1,
    }
    url = f"{DUCKDUCKGO_API}?{urllib.parse.urlencode(params)}"

    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        return []

    data = response.json()
    results: List[Dict[str, str]] = []

    abstract = data.get("AbstractText")
    abstract_url = data.get("AbstractURL")
    heading = data.get("Heading")
    if abstract:
        results.append(
            {
                "title": heading or "DuckDuckGo Abstract",
                "snippet": abstract,
                "url": abstract_url or "",
            }
        )

    for item in data.get("RelatedTopics", []):
        if isinstance(item, dict) and item.get("Text"):
            results.append(
                {
                    "title": item.get("FirstURL", "Related Topic"),
                    "snippet": item["Text"],
                    "url": item.get("FirstURL", ""),
                }
            )
        if len(results) >= max_results:
            break

    return results[:max_results]
