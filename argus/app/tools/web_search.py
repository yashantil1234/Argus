"""Multi-engine search retrieval with round-robin load distribution and zero-key fallback.

Supported search providers:
  1. Brave Search API (configured via BRAVE_API_KEY)
  2. Google Custom Search JSON API (configured via GOOGLE_SEARCH_API_KEY & GOOGLE_SEARCH_CX)
  3. Bing Web Search API (configured via BING_API_KEY / BING_SEARCH_API_KEY)
  4. DuckDuckGo HTML scraper (fallback web search)
  5. Wikipedia Search & Extract API (zero-key guaranteed factual fallback)

The manager balances requests across configured engines in a round-robin rotation
so no single service exhausts its quota, and falls back seamlessly if an engine
fails or is rate-limited.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.parse
from typing import Any, Callable, Dict, List, Optional

import bs4
import httpx

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# Individual Engine Adapters
# ---------------------------------------------------------------------------

def _search_brave(query: str, max_results: int, timeout: float) -> List[dict[str, str]]:
    """Search via Brave Search REST API (structured JSON, 2,000 free/month)."""
    api_key = os.getenv("BRAVE_API_KEY", "").strip()
    if not api_key:
        return []
    url = "https://api.search.brave.com/res/v1/web/search"
    headers = {"Accept": "application/json", "X-Subscription-Token": api_key}
    params = {"q": query, "count": str(max_results)}
    resp = httpx.get(url, headers=headers, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    items = data.get("web", {}).get("results", [])
    results: List[dict[str, str]] = []
    for item in items[:max_results]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("description", ""),
        })
    return results


def _search_google(query: str, max_results: int, timeout: float) -> List[dict[str, str]]:
    """Search via Google Custom Search JSON API (100 free/day)."""
    api_key = os.getenv("GOOGLE_SEARCH_API_KEY", "").strip() or os.getenv("GOOGLE_CSE_API_KEY", "").strip()
    cx = os.getenv("GOOGLE_SEARCH_CX", "").strip() or os.getenv("GOOGLE_CSE_ID", "").strip()
    if not api_key or not cx:
        return []
    url = "https://www.googleapis.com/customsearch/v1"
    params = {"key": api_key, "cx": cx, "q": query, "num": str(max(1, min(max_results, 10)))}
    resp = httpx.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    items = data.get("items", [])
    results: List[dict[str, str]] = []
    for item in items[:max_results]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": item.get("snippet", ""),
        })
    return results


def _search_bing(query: str, max_results: int, timeout: float) -> List[dict[str, str]]:
    """Search via Bing Web Search API (1,000 free/month)."""
    api_key = os.getenv("BING_API_KEY", "").strip() or os.getenv("BING_SEARCH_API_KEY", "").strip()
    if not api_key:
        return []
    url = "https://api.bing.microsoft.com/v7.0/search"
    headers = {"Ocp-Apim-Subscription-Key": api_key}
    params = {"q": query, "count": str(max_results)}
    resp = httpx.get(url, headers=headers, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    items = data.get("webPages", {}).get("value", [])
    results: List[dict[str, str]] = []
    for item in items[:max_results]:
        results.append({
            "title": item.get("name", ""),
            "url": item.get("url", ""),
            "snippet": item.get("snippet", ""),
        })
    return results


def _unwrap_ddg_url(url: str) -> str:
    """Extract destination URL from DuckDuckGo wrapper."""
    if "uddg=" in url:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return qs["uddg"][0]
    return url


def _search_duckduckgo(query: str, max_results: int, timeout: float) -> List[dict[str, str]]:
    """Search via DuckDuckGo HTML scraper."""
    response = httpx.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers=DEFAULT_HEADERS,
        timeout=timeout,
        follow_redirects=True,
    )
    response.raise_for_status()

    soup = bs4.BeautifulSoup(response.text, "html.parser")
    results: List[dict[str, str]] = []
    for res in soup.select(".result"):
        title_tag = res.select_one(".result__title a")
        snippet_tag = res.select_one(".result__snippet")

        if not title_tag:
            continue

        title = title_tag.get_text(strip=True)
        raw_url = title_tag.get("href", "")
        snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
        actual_url = _unwrap_ddg_url(raw_url)

        if actual_url and actual_url.startswith("http"):
            results.append({
                "title": title,
                "url": actual_url,
                "snippet": snippet,
            })
            if len(results) >= max_results:
                break
    return results


def _search_wikipedia(query: str, max_results: int, timeout: float) -> List[dict[str, str]]:
    """Search Wikipedia REST API with zero API keys required (reliable fallback)."""
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "utf8": "1",
        "srlimit": str(max_results),
    }
    resp = httpx.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    items = data.get("query", {}).get("search", [])
    results: List[dict[str, str]] = []
    for item in items[:max_results]:
        page_title = item.get("title", "")
        raw_snippet = item.get("snippet", "")
        clean_snippet = bs4.BeautifulSoup(raw_snippet, "html.parser").get_text(strip=True)
        encoded_title = urllib.parse.quote(page_title.replace(" ", "_"))
        page_url = f"https://en.wikipedia.org/wiki/{encoded_title}"
        results.append({
            "title": page_title,
            "url": page_url,
            "snippet": clean_snippet,
        })
    return results


# ---------------------------------------------------------------------------
# Multi-Engine Manager with Round-Robin Rotation and Fallback
# ---------------------------------------------------------------------------

class SearchEngineManager:
    """Dispatches search queries across multiple engines with quota-sharing rotation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rotation_idx = 0

    def _get_active_engines(self) -> List[tuple[str, Callable[[str, int, float], List[dict[str, str]]]]]:
        """Collect available engines based on environment variables."""
        configured: List[tuple[str, Callable[[str, int, float], List[dict[str, str]]]]] = []
        if os.getenv("BRAVE_API_KEY", "").strip():
            configured.append(("brave", _search_brave))
        if (os.getenv("GOOGLE_SEARCH_API_KEY", "").strip() or os.getenv("GOOGLE_CSE_API_KEY", "").strip()) and (
            os.getenv("GOOGLE_SEARCH_CX", "").strip() or os.getenv("GOOGLE_CSE_ID", "").strip()
        ):
            configured.append(("google", _search_google))
        if os.getenv("BING_API_KEY", "").strip() or os.getenv("BING_SEARCH_API_KEY", "").strip():
            configured.append(("bing", _search_bing))

        # Default fallbacks: DuckDuckGo HTML and Wikipedia API (zero keys)
        configured.append(("duckduckgo", _search_duckduckgo))
        configured.append(("wikipedia", _search_wikipedia))
        return configured

    def search(self, query: str, max_results: int = 3, timeout: float = 10.0) -> List[dict[str, str]]:
        engines = self._get_active_engines()
        if not engines:
            return []

        # Divide work evenly using round-robin start index across queries
        with self._lock:
            start_idx = self._rotation_idx % len(engines)
            self._rotation_idx += 1

        # Try engines in rotated order; fallback immediately if any fails
        ordered_engines = engines[start_idx:] + engines[:start_idx]
        for name, fn in ordered_engines:
            try:
                results = fn(query, max_results, timeout)
                if results:
                    logger.info("Search query %r succeeded using engine '%s' (%d results).", query, name, len(results))
                    return results
            except Exception as exc:
                logger.warning("Search engine '%s' failed for query %r: %s. Trying fallback...", name, query, exc)

        logger.error("All search engines exhausted with 0 results for query %r.", query)
        return []


_SEARCH_MANAGER = SearchEngineManager()


def search_web(query: str, max_results: int = 3, timeout: float = 10.0) -> List[dict[str, str]]:
    """Search the web for a query across rotated search engines and return top results."""
    logger.info("Searching web for query: %r (max_results=%d)", query, max_results)
    return _SEARCH_MANAGER.search(query, max_results=max_results, timeout=timeout)


def fetch_page_content(url: str, max_chars: int = 4000, timeout: float = 10.0) -> Optional[str]:
    """Fetch and clean the visible main text of a web page."""
    logger.info("Fetching page content from: %s", url)
    try:
        response = httpx.get(
            url,
            headers=DEFAULT_HEADERS,
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()

        soup = bs4.BeautifulSoup(response.text, "html.parser")

        # Strip unneeded noise
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
            tag.decompose()

        # Extract text from paragraph and article elements if available
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "article"])]
        full_text = "\n\n".join(p for p in paragraphs if len(p) > 20)

        # Fallback to general text if no substantial paragraphs were found
        if len(full_text) < 100:
            full_text = soup.get_text(" ", strip=True)

        # Clean multiple spaces / newlines
        cleaned = " ".join(full_text.split())
        if not cleaned:
            return None

        # Truncate safely
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "..."

        return cleaned

    except Exception as exc:
        logger.warning("Failed to fetch page %s: %s", url, exc)
        return None
