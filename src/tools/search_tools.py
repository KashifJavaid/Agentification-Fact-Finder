from __future__ import annotations

import os
import time
import re
from typing import List, Optional, Tuple
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

from agents import function_tool
from pydantic import BaseModel, Field
from tavily import TavilyClient
try:
	from ddgs import DDGS
except ImportError:
	try:
		from duckduckgo_search import DDGS
	except ImportError:
		DDGS = None
import requests
from bs4 import BeautifulSoup
from io import BytesIO
from pypdf import PdfReader

from src.tools.quality import rate_source


# Simple in-process cache (best effort)
_CACHE: dict[Tuple[str, int, str, str, str, str], tuple[float, "SearchResults"]] = {}
_CACHE_TTL_SECONDS = int(os.getenv("SEARCH_CACHE_TTL", "600"))

SESSION = requests.Session()
SESSION.headers.update({
	"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
})
SESSION_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "10"))


class SearchResult(BaseModel):
	"""Stable schema for a single web search result."""
	title: str = Field(..., description="Page title")
	url: str = Field(..., description="Page URL")
	snippet: str = Field(..., description="Short snippet or summary")
	quality: str = Field(default="Medium", description="High|Medium|Low rating by heuristic")
	domain: str = Field(default="", description="Domain of the URL")
	published_at: Optional[str] = Field(default=None, description="Best-effort published date string if available")
	score: float = Field(default=0.0, description="Relevance score used for ranking")


class SearchResults(BaseModel):
	"""Stable schema for web search results list."""
	results: List[SearchResult]
	provider: str = Field(default="tavily", description="Search provider used")


class FetchedPage(BaseModel):
	url: str
	status: int
	content_type: str
	text: str


def _get_tavily_client() -> TavilyClient | None:
	key = os.getenv("TAVILY_API_KEY")
	if not key:
		return None
	return TavilyClient(api_key=key)


def _serpapi_search(query: str, max_results: int) -> List[SearchResult]:
	"""Search via SerpAPI (Google) using SEARCH_API_KEY. Returns normalized results.

	If SEARCH_API_KEY is missing or an error occurs, returns an empty list.
	"""
	key = os.getenv("SEARCH_API_KEY")
	if not key:
		return []
	try:
		params = {
			"engine": "google",
			"q": query,
			"api_key": key,
			"num": max_results,
			"hl": "en",
		}
		r = SESSION.get("https://serpapi.com/search.json", params=params, timeout=SESSION_TIMEOUT)
		r.raise_for_status()
		data = r.json() if hasattr(r, "json") else {}
		rows: List[SearchResult] = []
		for item in (data.get("organic_results") or []):
			title = (item.get("title") or "").strip() or "Untitled"
			url_raw = (item.get("link") or "").strip()
			snippet_val = item.get("snippet") or item.get("snippet_highlighted_words") or ""
			if isinstance(snippet_val, list):
				snippet = " ".join(snippet_val)
			else:
				snippet = str(snippet_val).strip()
			url, domain = _canonicalize_url(url_raw)
			q = rate_source(url)
			pub = item.get("date") or item.get("published_date")
			rows.append(SearchResult(title=title, url=url, snippet=snippet, quality=q, domain=domain, published_at=pub))
			if len(rows) >= max_results:
				break
		return rows
	except Exception:
		return []


def _canonicalize_url(raw_url: str) -> Tuple[str, str]:
	"""Return (canonical_url, domain). Strips tracking params; keeps scheme/host/path/query minimal."""
	try:
		parsed = urlparse(raw_url)
		domain = parsed.netloc.lower()
		# remove common tracking params
		allowed_q = []
		for k, v in parse_qsl(parsed.query, keep_blank_values=False):
			if k.lower() in {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "gclid", "fbclid"}:
				continue
			allowed_q.append((k, v))
		clean = parsed._replace(query=urlencode(allowed_q, doseq=True))
		return urlunparse(clean), domain
	except Exception:
		return raw_url, ""


def _keywords_score(text: str, query: str) -> float:
	# very light scoring: term presence with small weights
	score = 0.0
	terms = [t for t in re.split(r"\W+", query.lower()) if t]
	low = text.lower()
	for t in terms:
		if t in low:
			score += 1.0
	return score


def _score_result(res: SearchResult, query: str) -> float:
	quality_w = {"High": 1.0, "Medium": 0.6, "Low": 0.2}.get(res.quality, 0.6)
	kw = _keywords_score((res.title or "") + " " + (res.snippet or ""), query)
	return kw * quality_w


def _ddg_search(query: str, max_results: int) -> List[SearchResult]:
	rows: List[SearchResult] = []
	if DDGS is None:
		print(f"⚠️  DuckDuckGo search unavailable - install 'ddgs' package")
		return rows
	try:
		with DDGS() as ddg:
			for item in ddg.text(query, max_results=max_results):
				url_raw = item.get("href") or item.get("url") or ""
				title = (item.get("title") or "").strip() or "Untitled"
				snippet = (item.get("body") or item.get("snippet") or "").strip()
				url, domain = _canonicalize_url(url_raw)
				q = rate_source(url)
				rows.append(SearchResult(title=title, url=url, snippet=snippet, quality=q, domain=domain))
		return rows
	except Exception:
		return rows


def _search_web_impl(
	query: str,
	count: int = 5,
	time_range: Optional[str] = None,
	include_domains: Optional[List[str]] = None,
	exclude_domains: Optional[List[str]] = None,
	fresh_only: bool = False,
	language: Optional[str] = None,
) -> SearchResults:
	client = _get_tavily_client()
	cache_key = (
		query,
		int(count or 5),
		str(time_range or ""),
		",".join(include_domains or []),
		",".join(exclude_domains or []),
		"1" if fresh_only else "0",
	)
	# Cache hit
	if _CACHE_TTL_SECONDS > 0 and cache_key in _CACHE:
		ts, cached = _CACHE[cache_key]
		if time.monotonic() - ts < _CACHE_TTL_SECONDS:
			return cached

	rows: List[SearchResult] = []
	provider = ""
	primary_used = False
	if client is not None:
		provider = "tavily"
		try:
			# Only pass required args to support simple mocks in tests
			resp = client.search(
				query=query,
				max_results=count,
			)
			raw_results = resp.get("results") or []
			for item in raw_results:
				title = (item.get("title") or "").strip() or "Untitled"
				url_raw = (item.get("url") or "").strip()
				snippet = (item.get("content") or item.get("snippet") or "").strip()
				pub = item.get("published_date") or item.get("date")
				url, domain = _canonicalize_url(url_raw)
				q = rate_source(url)
				rows.append(SearchResult(title=title, url=url, snippet=snippet, quality=q, domain=domain, published_at=pub))
			primary_used = True
		except Exception:
			provider = "tavily (error)"
	else:
		# Try SerpAPI if available
		serp_rows = _serpapi_search(query, count)
		if serp_rows:
			provider = "serpapi"
			rows.extend(serp_rows)
			primary_used = True
		else:
			provider = "tavily (missing api key)"

	# Fallback to DuckDuckGo if needed or to enrich
	if len(rows) < count:
		provider = f"{provider} + ddg" if provider else "ddg"
		enriched = _ddg_search(query, max_results=count)
		rows.extend(enriched)

	# Canonicalize, dedupe, score, filter
	seen_urls: set[str] = set()
	seen_domains_titles: set[Tuple[str, str]] = set()
	norm: List[SearchResult] = []
	for res in rows:
		url, domain = _canonicalize_url(res.url)
		res.url, res.domain = url, domain
		if not url or url in seen_urls:
			continue
		key = (domain, res.title.lower())
		if key in seen_domains_titles:
			continue
		res.score = _score_result(res, query)
		if fresh_only and res.published_at:
			m = re.search(r"(20\d{2})", str(res.published_at))
			if not m or int(m.group(1)) < (time.gmtime().tm_year - 2):
				continue
		norm.append(res)
		seen_urls.add(url)
		seen_domains_titles.add(key)

	norm.sort(key=lambda r: (-r.score, r.domain, r.title))
	out = SearchResults(results=norm[:count], provider=provider)
	if _CACHE_TTL_SECONDS > 0:
		_CACHE[cache_key] = (time.monotonic(), out)
	return out


@function_tool(description_override="Fetch a URL and return readability text after validating it is live.")
def fetch_clean(url: str, max_chars: int = 30000) -> FetchedPage:
	"""HEAD/GET validate a URL and extract readable text.

	Returns: FetchedPage(url, status, content_type, text) with text truncated to max_chars.
	"""
	try:
		# HEAD
		r = SESSION.head(url, allow_redirects=True, timeout=SESSION_TIMEOUT)
		status = int(getattr(r, "status_code", 0) or 0)
		# GET if likely HTML or unknown
		if status < 200 or status >= 400:
			# try GET anyway; some sites block HEAD
			r = SESSION.get(url, allow_redirects=True, timeout=SESSION_TIMEOUT)
			status = int(getattr(r, "status_code", 0) or 0)
		ct = r.headers.get("Content-Type", "")
		text = ""
		if "html" in ct.lower() or ct == "" or status == 200:
			try:
				soup = BeautifulSoup(r.text or "", "lxml")
				for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
					tag.decompose()
				text = soup.get_text(" ", strip=True)
			except Exception:
				text = r.text or ""
		if len(text) > max_chars:
			text = text[:max_chars]
		return FetchedPage(url=r.url or url, status=status, content_type=ct, text=text)
	except Exception:
		return FetchedPage(url=url, status=0, content_type="", text="")


@function_tool(description_override="Download a PDF and extract readable text.")
def pdf_extract(url: str, max_chars: int = 30000) -> FetchedPage:
	"""Fetch a PDF and return extracted text. On error, returns status=0 and empty text."""
	try:
		r = SESSION.get(url, allow_redirects=True, timeout=SESSION_TIMEOUT)
		status = int(getattr(r, "status_code", 0) or 0)
		ct = r.headers.get("Content-Type", "application/pdf")
		text = ""
		if status >= 200 and status < 400 and ("pdf" in ct.lower() or url.lower().endswith(".pdf")):
			pdf = PdfReader(BytesIO(r.content))
			for page in pdf.pages:
				try:
					text += page.extract_text() or ""
				except Exception:
					continue
			if len(text) > max_chars:
				text = text[:max_chars]
		return FetchedPage(url=r.url or url, status=status, content_type=ct, text=text)
	except Exception:
		return FetchedPage(url=url, status=0, content_type="", text="")


@function_tool(description_override="Search the web and return ranked results with title, url, snippet, quality, and score.")
def search_web(
	query: str,
	count: int = 5,
	time_range: Optional[str] = None,
	include_domains: Optional[List[str]] = None,
	exclude_domains: Optional[List[str]] = None,
	fresh_only: bool = False,
	language: Optional[str] = None,
) -> SearchResults:
	"""Perform a web search using Tavily with DuckDuckGo fallback and return normalized, ranked results."""
	return _search_web_impl(
		query=query,
		count=count,
		time_range=time_range,
		include_domains=include_domains,
		exclude_domains=exclude_domains,
		fresh_only=fresh_only,
		language=language,
	)
