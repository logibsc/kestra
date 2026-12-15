import json
from pathlib import Path
from typing import Any


def parse_arxiv_feed(xml_content: bytes) -> list[dict[str, Any]]:
    """Parse arXiv Atom XML response into normalized paper metadata dicts."""
    import xmltodict

    data = xmltodict.parse(xml_content)
    entries = data.get("feed", {}).get("entry", [])
    if isinstance(entries, dict):
        entries = [entries]

    papers: list[dict[str, Any]] = []
    for entry in entries:
        pdf_link = None
        links = entry.get("link", [])
        if isinstance(links, dict):
            links = [links]
        for link in links:
            if link.get("@title") == "pdf" or link.get("@type") == "application/pdf":
                pdf_link = link.get("@href")
                break

        papers.append({
            "id": entry.get("id"),
            "title": entry.get("title", "").replace("\n", " ").strip(),
            "summary": entry.get("summary", "").replace("\n", " ").strip(),
            "pdf_url": pdf_link,
        })
    return papers


def fetch_arxiv_papers(
    base_url: str,
    search_category: str,
    max_results: int,
    timeout: int = 30,
) -> list[dict[str, Any]]:
    """Query the arXiv API and return parsed paper metadata."""
    import requests

    params = {
        "search_query": f"cat:{search_category}",
        "start": 0,
        "max_results": max_results,
    }
    resp = requests.get(base_url, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_arxiv_feed(resp.content)


def run_kestra_extract_arxiv(
    base_url: str,
    search_category: str,
    max_results: int,
    output_path: str = "papers.json",
) -> None:
    """Kestra entrypoint: fetch arXiv metadata and write papers.json."""
    papers = fetch_arxiv_papers(
        base_url=base_url,
        search_category=search_category,
        max_results=max_results,
    )
    Path(output_path).write_text(json.dumps(papers), encoding="utf-8")
    print(f"Extracted {len(papers)} arXiv paper(s) to {output_path}")

