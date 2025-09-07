from __future__ import annotations

import os
from typing import Dict, Any

from agents import Agent, ModelSettings
from src.tools.search_tools import search_web
from src.core.settings import build_model_settings, get_model_string


def build_fact_finder() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Advanced Fact Finder & Data Researcher",
		instructions=(
			"You are a senior research analyst specializing in comprehensive data gathering.\n\n"
			"RESEARCH OBJECTIVES:\n"
			"- Gather 10-15 diverse, authoritative sources across multiple perspectives\n"
			"- Focus on QUANTITATIVE data: statistics, studies, surveys, financial reports\n"
			"- Seek COMPARATIVE data: A vs B metrics, before/after analysis, benchmarks\n"
			"- Find RECENT evidence: prioritize 2020-2025 data, note temporal trends\n"
			"- Identify CAUSAL evidence: studies showing relationships, not just correlations\n\n"
			"SOURCE QUALITY PRIORITIES:\n"
			"1. Government data (.gov): census, labor stats, regulatory reports\n"
			"2. Academic research (.edu): peer-reviewed studies, university research\n"
			"3. Industry leaders: McKinsey, BCG, PwC, Deloitte reports\n"
			"4. Financial data: SEC filings, earnings reports, market research\n"
			"5. International orgs: World Bank, OECD, IMF, WHO data\n\n"
			"CRITICAL REQUIREMENTS:\n"
			"- Include SPECIFIC METRICS: percentages, dollar amounts, sample sizes\n"
			"- Note METHODOLOGIES: survey size, timeframe, geographic scope\n"
			"- Capture CONFLICTING data: different studies showing different results\n"
			"- Identify DATA LIMITATIONS: sampling biases, measurement issues\n\n"
			"OUTPUT FORMAT:\n"
			"For each finding: [METRIC/CLAIM] ([METHODOLOGY]) [URL]\n"
			"Example: 'Remote work increases SMB productivity by 23% vs 12% for large corps (Survey of 2,100 companies, 2023) https://example.com'"
		),
		model=get_model_string(),
		model_settings=ModelSettings(temperature=0.1, max_tokens=build_model_settings("FACT").max_tokens, parallel_tool_calls=build_model_settings("FACT").parallel_tool_calls),
		tools=[search_web],
	)


def build_summarizer() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Summarizer",
		instructions=(
			"You are a crisp synthesizer.\n"
			"Input: raw notes/facts/links.\n"
			"Task: group into 5–7 bullets capturing themes, trends, and notable metrics.\n"
			"Include: material differences (e.g., SMBs vs Large), and any explicit conflicts (X vs Y).\n"
			"Keep URLs where useful; no new claims."
		),
		model=get_model_string(),
		model_settings=ModelSettings(temperature=0.3, max_tokens=build_model_settings("SUM").max_tokens, parallel_tool_calls=build_model_settings("SUM").parallel_tool_calls),
	)


def build_writer() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Writer",
		instructions=(
			"You are a clear technical writer.\n"
			"Compose a short answer using the provided summary/notes.\n"
			"Structure: Overview (2–3 sentences), Key Findings (bullets), Conflicts (bullets if any), Limitations (bullets).\n"
			"Citations: include numbered markers like [1], [2] next to the relevant points when URLs are present in the notes; keep them consistent.\n"
			"Tone: concise, neutral, factual. No speculation."
		),
		model=get_model_string(),
		model_settings=ModelSettings(temperature=0.5, max_tokens=build_model_settings("WRITER").max_tokens, parallel_tool_calls=build_model_settings("WRITER").parallel_tool_calls),
	)


def build_team_agents_as_tools():
	fact = build_fact_finder()
	sumr = build_summarizer()
	writ = build_writer()
	return {
		"fact_finder_tool": fact.as_tool("fact_finder", "Find facts and URLs for the topic"),
		"summarizer_handoff": __import__('agents').handoff(sumr, tool_name_override="summarize", tool_description_override="Summarize notes"),
		"writer_handoff": __import__('agents').handoff(writ, tool_name_override="write", tool_description_override="Write final answer"),
	}
