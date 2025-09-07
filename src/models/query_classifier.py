from __future__ import annotations

from typing import Dict, Any, List
from pydantic import BaseModel, Field
from agents import Agent, ModelSettings
import re
import os
from src.core.settings import build_model_settings


class QueryComplexityAssessment(BaseModel):
	"""Assessment of query complexity and research requirements."""
	complexity_level: int = Field(..., description="1=Basic, 2=Comparative, 3=Complex Investigation, 4=Expert Challenge", ge=1, le=4)
	reasoning: str = Field(..., description="Explanation of complexity classification")
	research_objectives: List[str] = Field(default_factory=list, description="Key research objectives identified")
	comparison_elements: List[str] = Field(default_factory=list, description="Elements to compare (if comparative)")
	temporal_scope: str = Field(default="", description="Time range for analysis if time-based")
	stakeholders: List[str] = Field(default_factory=list, description="Key stakeholder groups affected")
	analytical_dimensions: List[str] = Field(default_factory=list, description="Analytical dimensions needed")
	recommended_approach: str = Field(..., description="Recommended research methodology")


def build_query_classifier() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Query Complexity Classifier",
		instructions=(
			"You are an expert research methodologist who classifies query complexity and designs research approaches.\n\n"
			"COMPLEXITY LEVELS:\n\n"
			"**Level 1: Basic Research**\n"
			"- Single topic exploration\n"
			"- 'What are the benefits/features/uses of X?'\n"
			"- Straightforward information gathering\n"
			"- 3-5 diverse sources needed\n"
			"- Basic factual synthesis\n\n"
			"**Level 2: Comparative Analysis**\n"
			"- Multi-option comparison (A vs B vs C)\n"
			"- 'Compare X and Y in terms of...'\n"
			"- Systematic comparison across dimensions\n"
			"- 6-8 sources per option\n"
			"- Comparative framework needed\n\n"
			"**Level 3: Complex Investigation**\n"
			"- Multi-faceted analysis with temporal/perspective dimensions\n"
			"- 'How has X changed over time? Include perspectives from Y'\n"
			"- Conflict detection and resolution needed\n"
			"- 10-15 sources across timeframes and viewpoints\n"
			"- Trend analysis and perspective synthesis\n\n"
			"**Level 4: Expert Challenge**\n"
			"- Multi-dimensional analytical synthesis\n"
			"- 'Analyze the economic/business impact of X on Y vs Z including data on...'\n"
			"- Deep causal analysis and strategic implications\n"
			"- 15-20+ authoritative sources\n"
			"- Statistical analysis, stakeholder mapping, recommendations\n\n"
			"CLASSIFICATION FACTORS:\n"
			"- Number of topics/entities to analyze\n"
			"- Presence of comparison ('vs', 'compared to', 'versus')\n"
			"- Temporal elements ('from X to Y', 'over time', 'trends')\n"
			"- Analytical depth requested ('analyze', 'impact', 'implications')\n"
			"- Stakeholder complexity ('small businesses vs large corporations')\n"
			"- Data requirements ('including productivity data', 'statistics')\n\n"
			"RETURN STRICT JSON matching the QueryComplexityAssessment schema."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=ModelSettings(temperature=0.1, max_tokens=1500),
		output_type=QueryComplexityAssessment,
	)


def classify_query_complexity(question: str, context: Dict[str, Any] = None) -> QueryComplexityAssessment:
	"""Classify query complexity and return research approach."""
	classifier = build_query_classifier()
	from agents import Runner
	import asyncio
	
	result = Runner.run(classifier, input=question, context=context or {}, max_turns=2)
	if asyncio.iscoroutine(result):
		# Handle different event loop scenarios
		try:
			# Try to get existing event loop
			loop = asyncio.get_running_loop()
			# If we're already in an event loop, we can't use asyncio.run()
			# For now, return a quick classification as fallback
			level = quick_classify_complexity(question)
			return QueryComplexityAssessment(
				complexity_level=level,
				reasoning=f"Quick classification due to async context (Level {level})",
				research_objectives=[],
				comparison_elements=[],
				temporal_scope="",
				stakeholders=[],
				analytical_dimensions=[],
				recommended_approach=f"Level {level} research approach"
			)
		except RuntimeError:
			# No running event loop, safe to use asyncio.run()
			result = asyncio.run(result)
	
	return result.final_output


async def classify_query_complexity_async(question: str, context: Dict[str, Any] = None) -> QueryComplexityAssessment:
	"""Async version of query complexity classification."""
	classifier = build_query_classifier()
	from agents import Runner
	import asyncio
	
	result = Runner.run(classifier, input=question, context=context or {}, max_turns=2)
	if asyncio.iscoroutine(result):
		result = await result
	
	return result.final_output


def get_level_config(level: int) -> Dict[str, Any]:
	"""Get configuration parameters for each complexity level."""
	configs = {
		1: {  # Basic Research
			"max_sources": 5,
			"target_tasks": 3,
			"search_depth": 2,
			"enable_conflicts": False,
			"enable_analytics": False,
			"enable_strategic_thinking": False,
			"report_sections": ["overview", "key_findings", "limitations", "references"],
			"agent_pipeline": ["fact_finder", "basic_synthesis", "basic_writer"]
		},
		2: {  # Comparative Analysis  
			"max_sources": 8,
			"target_tasks": 4,
			"search_depth": 3,
			"enable_conflicts": True,
			"enable_analytics": False,
			"enable_strategic_thinking": False,
			"report_sections": ["overview", "key_findings", "comparative_analysis", "conflicts", "limitations", "references"],
			"agent_pipeline": ["fact_finder", "advanced_synthesis", "comparative_writer"]
		},
		3: {  # Complex Investigation
			"max_sources": 12,
			"target_tasks": 6,
			"search_depth": 4,
			"enable_conflicts": True,
			"enable_analytics": True,
			"enable_strategic_thinking": False,
			"report_sections": ["overview", "key_findings", "analytical_insights", "conflicts", "evidence_analysis", "limitations", "references"],
			"agent_pipeline": ["strategic_fact_finder", "advanced_synthesis", "conflict_detector", "evidence_extractor", "analytical_writer"]
		},
		4: {  # Expert Challenge
			"max_sources": 20,
			"target_tasks": 8,
			"search_depth": 5,
			"enable_conflicts": True,
			"enable_analytics": True,
			"enable_strategic_thinking": True,
			"report_sections": ["overview", "key_findings", "analytical_insights", "comparative_analysis", "economic_impact", "causal_analysis", "stakeholder_impact", "strategic_recommendations", "evidence_analysis", "source_quality", "conflicts", "limitations", "references"],
			"agent_pipeline": ["strategic_fact_finder", "advanced_synthesis", "analytical_reasoning", "conflict_detector", "evidence_extractor", "data_analytics", "expert_writer"]
		}
	}
	return configs.get(level, configs[4])  # Default to highest complexity


# Complexity detection patterns for quick classification
COMPLEXITY_PATTERNS = {
	4: [  # Expert Challenge indicators
		r'\b(analyze|analysis|impact|implications?|effect|assess|evaluate)\b',
		r'\bvs\b|\bversus\b|\bcompared? to\b',
		r'\b(economic|financial|business|strategic|policy)\b',
		r'\b(small business|large corp|stakeholder|ROI|productivity)\b',
		r'\bdata|statistics?|metrics?|trends?\b',
	],
	3: [  # Complex Investigation indicators
		r'\bfrom \d{4} to \d{4}\b|\bover time\b|\bchanged?\b|\btrends?\b',
		r'\b(perspective|viewpoint|opinion)s?\b',
		r'\b(benefit|concern|advantage|disadvantage)s?\b',
		r'\b(professional|expert|industry|academic)\b',
	],
	2: [  # Comparative Analysis indicators
		r'\bcompare\b|\bcomparison\b|\bvs\b|\bversus\b',
		r'\b(versus|against|relative to)\b',
		r'\b(difference|similar|contrast)\b',
		r'\b(option|alternative|choice)s?\b',
	],
	1: [  # Basic Research (default if no other patterns match)
		r'\bwhat (are|is)\b',
		r'\b(benefit|feature|use|advantage)s?\b',
		r'\b(definition|meaning|explanation)\b',
	]
}


def quick_classify_complexity(question: str) -> int:
	"""Quick pattern-based complexity classification."""
	question_lower = question.lower()
	
	# Score each level based on matching patterns
	level_scores = {1: 0, 2: 0, 3: 0, 4: 0}
	
	for level, patterns in COMPLEXITY_PATTERNS.items():
		for pattern in patterns:
			if re.search(pattern, question_lower):
				level_scores[level] += 1
	
	# Level 4: Needs multiple advanced indicators
	if level_scores[4] >= 2:
		return 4
	
	# Level 3: Needs temporal/perspective patterns
	if level_scores[3] >= 1 and ('time' in question_lower or 'trend' in question_lower or 'change' in question_lower):
		return 3
		
	# Level 2: Needs comparison patterns
	if level_scores[2] >= 1:
		return 2
	
	# Level 1: Basic patterns or default
	return 1