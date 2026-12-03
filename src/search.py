"""
Tavily search and safety-bounded BeautifulSoup web crawler for Zenith.
"""
import ipaddress
import os
import re
import socket
import time
from typing import List, Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tavily import TavilyClient

from src.state import SearchResult

load_dotenv()


def _extract_domain(url: str) -> str:
    """Extract clean hostname from a URL."""
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def _is_safe_public_url(url: str) -> bool:
    """
    Validate URL against tool execution safety boundaries:
    - Only http/https schemes allowed
    - Blocks localhost, loopback, link-local, and private network addresses
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        hostname = (parsed.hostname or "").strip().lower()
        if not hostname or hostname in {"localhost", "0.0.0.0", "::1"}:
            return False
        if hostname.endswith(".local") or hostname.endswith(".internal"):
            return False

        # Direct IP literal check
        try:
            ip_obj = ipaddress.ip_address(hostname)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
            ):
                return False
            return True
        except ValueError:
            pass

        # Resolve DNS to guard against SSRF onto private subnets
        try:
            resolved_ip = socket.gethostbyname(hostname)
            ip_obj = ipaddress.ip_address(resolved_ip)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
            ):
                return False
        except Exception:
            # DNS resolution failure will safely fail during HTTP fetch
            return True

        return True
    except Exception:
        return False


class TavilySearch:
    """Wrapper for Tavily API with safety-bounded BeautifulSoup deep crawling."""

    USER_AGENT = (
        "Mozilla/5.0 (compatible; ZenithResearchAgent/1.0; +https://github.com/Sandeep1108c)"
    )

    def __init__(self, api_key: Optional[str] = None):
        """Initialize Tavily client."""
        if api_key is None:
            api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise ValueError("TAVILY_API_KEY not found in environment variables")

        self.client = TavilyClient(api_key=api_key)

    def crawl_url(self, url: str, timeout: int = 4, max_chars: int = 4000) -> str:
        """
        Fetch and extract clean text from a public web page using BeautifulSoup.
        Enforces strict scheme, IP-safety, timeout, and content-type boundaries.
        """
        if not _is_safe_public_url(url):
            return ""

        try:
            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": self.USER_AGENT},
                stream=True,
                allow_redirects=True,
            )
            # Re-verify final destination URL after redirects
            if not _is_safe_public_url(response.url):
                response.close()
                return ""
            if response.status_code >= 400:
                response.close()
                return ""

            content_type = (response.headers.get("Content-Type") or "").lower()
            if not any(ct in content_type for ct in ("text/html", "text/plain", "application/xhtml")):
                response.close()
                return ""

            # Cap download size (1.5 MB) to prevent memory-exhaustion from huge pages
            body = b""
            for chunk in response.iter_content(chunk_size=65536):
                body += chunk
                if len(body) > 1_500_000:
                    break
            response.close()
            encoding = response.encoding or "utf-8"
            page_text = body.decode(encoding, errors="replace")

            if "text/plain" in content_type:
                cleaned = re.sub(r"\s+", " ", page_text).strip()
                return cleaned[:max_chars]

            soup = BeautifulSoup(page_text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "svg"]):
                tag.decompose()

            # Prefer main article content when present
            main_node = soup.find("main") or soup.find("article") or soup.body or soup
            text = main_node.get_text(separator=" ", strip=True)
            cleaned = re.sub(r"\s+", " ", text).strip()
            return cleaned[:max_chars]
        except Exception:
            return ""

    def search(
        self,
        query: str,
        search_depth: str = "advanced",
        max_results: int = 5,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        hop_depth: int = 0,
        crawl_short_snippets: bool = True,
    ) -> List[SearchResult]:
        """
        Execute Tavily search with deterministic retries and optional BS4 enrichment.
        """
        kwargs = {
            "query": query,
            "search_depth": search_depth,
            "max_results": max_results,
        }
        if include_domains:
            kwargs["include_domains"] = include_domains
        if exclude_domains:
            kwargs["exclude_domains"] = exclude_domains

        response = None
        last_error: Optional[Exception] = None

        for attempt in range(2):
            try:
                response = self.client.search(**kwargs)
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.8)

        if response is None:
            print(f"Error during Tavily search for '{query}': {last_error}")
            return []

        results: List[SearchResult] = []
        raw_items = response.get("results", [])

        for idx, item in enumerate(raw_items):
            url = item.get("url", "")
            title = (item.get("title") or _extract_domain(url) or "Untitled Source").strip()
            snippet = (item.get("content") or "").strip()
            enriched_content = snippet

            if crawl_short_snippets and idx < 2 and len(snippet) < 300 and url:
                crawled = self.crawl_url(url)
                if crawled and len(crawled) > len(snippet):
                    enriched_content = f"{snippet}\n\n[Extracted Page Context]: {crawled[:1800]}".strip()

            results.append(
                SearchResult(
                    query=query,
                    url=url,
                    title=title,
                    content=enriched_content,
                    raw_excerpt=snippet[:400],
                    score=float(item.get("score", 0.0) or 0.0),
                    hop_depth=hop_depth,
                    cached=False,
                    domain=_extract_domain(url),
                )
            )

        return results

    def get_search_context(
        self,
        query: str,
        search_depth: str = "advanced",
        max_results: int = 5,
    ) -> str:
        """Get a formatted context string directly from Tavily search results."""
        try:
            return self.client.get_search_context(
                query=query,
                search_depth=search_depth,
                max_results=max_results,
            )
        except Exception as exc:
            print(f"Error getting search context: {exc}")
            return ""
