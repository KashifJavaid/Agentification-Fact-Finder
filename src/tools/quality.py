from __future__ import annotations

from urllib.parse import urlparse


def rate_source(url: str) -> str:
	"""Rate source quality by URL heuristics.
	- High: .gov, .edu, major news domains
	- Medium: wikipedia.org, reputable industry sites
	- Low: obvious blogs/forums or unknown TLDs
	"""
	if not url:
		return "Low"
	try:
		netloc = urlparse(url).netloc.lower()
	except Exception:
		return "Low"

	high_keywords = [
		".gov", ".edu",
		"nytimes.com", "bbc.com", "theguardian.com", "reuters.com", "apnews.com", "bloomberg.com",
	]
	medium_keywords = ["wikipedia.org", "medium.com", "forbes.com", "industry" ]
	low_keywords = ["blogspot.com", "wordpress.com", "substack.com", "reddit.com", "quora.com"]

	if any(k in netloc for k in high_keywords):
		return "High"
	if any(k in netloc for k in medium_keywords):
		return "Medium"
	if any(k in netloc for k in low_keywords):
		return "Low"
	# Default to Medium when unknown
	return "Medium"
