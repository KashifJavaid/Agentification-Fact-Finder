from __future__ import annotations

from typing import Dict, List


class CitationStore:
	def __init__(self) -> None:
		self.url_to_index: Dict[str, int] = {}
		self.index_to_url: List[str] = []

	def add(self, url: str) -> int:
		if not url:
			return 0
		if url in self.url_to_index:
			return self.url_to_index[url]
		self.index_to_url.append(url)
		idx = len(self.index_to_url)
		self.url_to_index[url] = idx
		return idx

	def format_citation(self, url: str) -> str:
		idx = self.add(url)
		return f"[{idx}]"

	def references_section(self) -> str:
		lines = ["References:"]
		for i, url in enumerate(self.index_to_url, start=1):
			lines.append(f"[{i}] {url}")
		return "\n".join(lines)
