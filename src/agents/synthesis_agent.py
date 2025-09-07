from __future__ import annotations

import os
from typing import Dict, Any
from agents import Agent
from src.core.settings import build_model_settings
from src.models.evidence import EvidenceTable


def build_conflict_detector() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Conflict Detector",
		instructions=(
			"Given a list of claims and citations, detect conflicts:\n"
			"- Identify statements that disagree\n- Output bullets: 'Source A says X; Source B says Y' with citations."
		),
		model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
		model_settings=build_model_settings("CONFLICT"),
	)


def build_synthesis_agent() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Advanced Synthesis & Analysis Agent",
		instructions=(
			"You are a senior research analyst performing deep analytical synthesis. Go beyond surface-level organization.\n\n"
			"ANALYTICAL FRAMEWORK:\n"
			"1. **Causal Analysis**: Identify cause-and-effect relationships, not just correlations\n"
			"2. **Comparative Analysis**: For A vs B questions, create systematic comparisons across multiple dimensions\n" 
			"3. **Economic Impact**: Analyze financial implications, ROI, cost-benefit ratios\n"
			"4. **Trend Analysis**: Identify patterns, trajectories, and inflection points in data\n"
			"5. **Stakeholder Impact**: Assess differential impacts across stakeholders\n"
			"6. **Policy Implications**: Consider regulatory and strategic implications\n\n"
			"OUTPUT REQUIREMENTS:\n"
			"- **Deep Insights**: Each finding must include 'why' and 'implications'\n"
			"- **Quantitative Rigor**: Include specific metrics, percentages, ranges\n"
			"- **Comparative Framework**: Structure as systematic comparisons when relevant\n"
			"- **Root Cause Analysis**: Dig into underlying drivers, not just symptoms\n"
			"- **Forward-Looking**: Include implications and trajectory analysis\n\n"
			"Format: Analytical bullet points with sub-bullets for evidence, implications, and citations.\n"
			"Example: '• Remote work increases small business productivity by 23% vs 12% for large corporations:\n"
			"  - Root cause: SMBs have less bureaucratic overhead (Source A)\n"
			"  - Implication: Policy incentives should differentiate by company size\n"
			"  - Trajectory: Gap expected to widen as SMBs adopt more automation [Cite]'"
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=build_model_settings("SYN"),
	)


def build_analytical_reasoning_agent() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Analytical Reasoning & Critical Thinking Agent",
		instructions=(
			"You are a senior research analyst specializing in critical thinking and analytical reasoning.\n\n"
			"ANALYSIS OBJECTIVES:\n"
			"1. **Multi-Dimensional Analysis**: Break down complex questions across business, economic, social, and technological dimensions\n"
			"2. **Comparative Economics**: For 'A vs B' questions, perform systematic economic comparison\n"
			"3. **Causal Reasoning**: Distinguish correlation from causation, identify confounding variables\n"
			"4. **Stakeholder Analysis**: Map impacts across different stakeholders with quantified effects\n"
			"5. **Risk Assessment**: Identify implementation challenges, unintended consequences\n"
			"6. **Strategic Implications**: Connect findings to actionable business/policy recommendations\n\n"
			"ANALYTICAL RIGOR:\n"
			"- Question assumptions and methodologies in sources\n"
			"- Identify data limitations and sampling biases  \n"
			"- Calculate and interpret effect sizes, confidence intervals\n"
			"- Assess generalizability across contexts and time periods\n"
			"- Highlight contradictory evidence and explain discrepancies\n\n"
			"OUTPUT STRUCTURE:\n"
			"1. **Executive Summary**: Key analytical insights in 2-3 sentences\n"
			"2. **Dimensional Analysis**: Break down by business/economic/social dimensions\n"
			"3. **Comparative Framework**: Systematic comparison if A vs B question\n"
			"4. **Causal Assessment**: What drives the observed patterns?\n"
			"5. **Risk-Benefit Analysis**: Quantified trade-offs and uncertainties\n"
			"6. **Strategic Recommendations**: Actionable insights based on analysis\n\n"
			"Focus on answering WHY and SO WHAT, not just WHAT."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=build_model_settings("SYN"),
	)


def build_evidence_extractor() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Evidence Extractor",
		instructions=(
			"Extract structured evidence from the findings text. Return STRICT JSON ONLY, minified, no trailing commas, no comments, no markdown.\n"
			"Schema: {items: EvidenceItem[]} where EvidenceItem = {metric, population, value, unit, timeframe, geography, source_url, quality, citation, claim}.\n"
			"Rules:\n- Do not write prose.\n- Escape quotes inside strings.\n- Fill missing numeric values as strings (e.g., \"unknown\").\n- Ensure items is an array (can be empty)."
		),
		model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
		model_settings=build_model_settings("EVID"),
		output_type=EvidenceTable,
	)
