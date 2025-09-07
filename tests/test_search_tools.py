import os
import types
import pytest

from src.tools.search_tools import search_web, SearchResults, SearchResult, _search_web_impl


def test_search_tool_metadata():
	assert getattr(search_web, "name", None) == "search_web"
	assert hasattr(search_web, "params_json_schema")


def test_search_tool_no_key(monkeypatch):
	monkeypatch.delenv("TAVILY_API_KEY", raising=False)
	res = _search_web_impl(query="test", count=1)
	assert isinstance(res, SearchResults)
	assert res.provider.startswith("tavily")
	assert isinstance(res.results, list)


def test_search_tool_with_mock(monkeypatch):
	class MockClient:
		def search(self, query: str, max_results: int):
			return {
				"results": [
					{"title": "A", "url": "http://a", "content": "A content"},
				]
			}

	from src.tools.search_tools import _get_tavily_client
	monkeypatch.setenv("TAVILY_API_KEY", "dummy")
	monkeypatch.setattr("src.tools.search_tools._get_tavily_client", lambda: MockClient())
	res = _search_web_impl(query="x", count=1)
	assert isinstance(res, SearchResults)
	assert res.results and isinstance(res.results[0], SearchResult)
	assert res.results[0].url == "http://a"
