from __future__ import annotations

from typing import List, Dict, Any
from pydantic import BaseModel, Field
from agents import Agent
import os
from src.core.settings import build_model_settings


class Task(BaseModel):
	"""Single research task.
	- description: short human-readable task
	- queries: list of concrete web search queries to run
	"""
	description: str = Field(..., min_length=3, max_length=200)
	queries: List[str] = Field(default_factory=list)


class StrategicThinking(BaseModel):
	"""Strategic analysis before planning research tasks."""
	key_researchers: List[str] = Field(default_factory=list, description="Names of key researchers/experts in this domain")
	important_studies: List[str] = Field(default_factory=list, description="Specific studies, reports, or datasets to target")
	data_sources: List[str] = Field(default_factory=list, description="Specific organizations, databases, or repositories")
	search_strategy: str = Field(..., description="Overall approach for gathering comprehensive data")
	domain_expertise: List[str] = Field(default_factory=list, description="Domain-specific terms, metrics, or concepts to include")


class TaskPlan(BaseModel):
	"""Strict task plan for research: list of tasks."""
	tasks: List[Task] = Field(default_factory=list)


def build_strategic_thinking_agent() -> Agent:
	return Agent(
		name="Strategic Thinker",
		instructions=(
			"You are a research strategist. Think step-by-step about the research approach.\n\n"
			"Think through each aspect carefully:\n"
			"1. Who are the key researchers and experts in this field? (Think of actual names)\n"
			"2. What specific studies, reports, or datasets should be prioritized?\n"
			"3. Which data sources would be most authoritative? (Think government agencies, institutions)\n"
			"4. What's the overall search strategy for comprehensive coverage?\n"
			"5. What domain-specific terms, metrics, or concepts are crucial?\n\n"
			"Focus on SPECIFIC, ACTIONABLE intelligence rather than generic categories.\n"
			"Return STRICT JSON matching the schema exactly. No prose."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=build_model_settings("FACT"),
		output_type=StrategicThinking,
	)


def build_enhanced_planning_agent() -> Agent:
	return Agent(
		name="Enhanced Planner",
		instructions=(
			"Using the strategic thinking provided, create focused research tasks with expert-level queries.\n"
			"Target specific researchers, studies, and data sources mentioned in the strategy.\n"
			"Include:\n"
			"- Queries targeting specific experts by name (e.g., 'Nick Bloom remote work productivity')\n"
			"- Searches for specific studies or datasets mentioned\n"
			"- Domain-specific terminology and metrics\n"
			"- High-quality source hints (site:.gov, site:.edu, specific organizations)\n\n"
			"Create 6-8 strategic tasks covering different angles. Return STRICT JSON matching the schema exactly. No prose."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=build_model_settings("PLAN"),
		output_type=TaskPlan,
	)


def build_planning_agent() -> Agent:
	"""Legacy planning agent for backward compatibility"""
	return Agent(
		name="Planner",
		instructions=(
			"Plan the research into small, focused tasks. Return STRICT JSON matching the schema exactly. No prose.\n"
			"Include: 6–10 tasks covering perspectives (stakeholders), geographies, axes (benefits/risks/metrics), and timeframes if relevant.\n"
			"Each task: a clear description + 1–3 specific web search queries with metric/domain hints (e.g., eNPS, TCO, site:.gov).\n"
			"Output ONLY JSON."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=build_model_settings("PLAN"),
		output_type=TaskPlan,
	)
