from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET
from typing import Dict, List

import requests


ARXIV_API = "http://export.arxiv.org/api/query"


def search_arxiv(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
    }
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"

    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        return []

    root = ET.fromstring(response.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    results: List[Dict[str, str]] = []
    for entry in root.findall("atom:entry", ns):
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
        link = ""
        for l in entry.findall("atom:link", ns):
            if l.attrib.get("rel") == "alternate":
                link = l.attrib.get("href", "")
                break
        results.append({"title": title, "summary": summary, "url": link})

    return results
