from __future__ import annotations

import os
from typing import Dict, Any, List
from agents import Agent, ModelSettings
from pydantic import BaseModel, Field


# Level-specific report models
class BasicReportModel(BaseModel):
	"""Level 1: Basic Research Report"""
	overview: str = Field(default="")
	key_findings: List[str] = Field(default_factory=list)
	limitations: List[str] = Field(default_factory=list)
	references: List[str] = Field(default_factory=list)


class ComparativeReportModel(BaseModel):
	"""Level 2: Comparative Analysis Report"""
	overview: str = Field(default="")
	key_findings: List[str] = Field(default_factory=list)
	comparative_analysis: List[str] = Field(default_factory=list)
	conflicts: List[str] = Field(default_factory=list)
	limitations: List[str] = Field(default_factory=list)
	references: List[str] = Field(default_factory=list)


class ComplexInvestigationReportModel(BaseModel):
	"""Level 3: Complex Investigation Report"""
	overview: str = Field(default="")
	key_findings: List[str] = Field(default_factory=list)
	analytical_insights: List[str] = Field(default_factory=list)
	temporal_analysis: List[str] = Field(default_factory=list)
	perspective_synthesis: List[str] = Field(default_factory=list)
	conflicts: List[str] = Field(default_factory=list)
	evidence_analysis: List[str] = Field(default_factory=list)
	limitations: List[str] = Field(default_factory=list)
	references: List[str] = Field(default_factory=list)


class ExpertChallengeReportModel(BaseModel):
	"""Level 4: Expert Challenge Report"""
	overview: str = Field(default="")
	key_findings: List[str] = Field(default_factory=list)
	analytical_insights: List[str] = Field(default_factory=list)
	comparative_analysis: List[str] = Field(default_factory=list)
	economic_impact: List[str] = Field(default_factory=list)
	causal_analysis: List[str] = Field(default_factory=list)
	stakeholder_impact: List[str] = Field(default_factory=list)
	strategic_recommendations: List[str] = Field(default_factory=list)
	evidence_analysis: List[str] = Field(default_factory=list)
	source_quality: List[str] = Field(default_factory=list)
	conflicts: List[str] = Field(default_factory=list)
	limitations: List[str] = Field(default_factory=list)
	references: List[str] = Field(default_factory=list)


def build_level_appropriate_report_writer(complexity_level: int) -> Agent[Dict[str, Any]]:
	"""Build report writer appropriate for the complexity level."""
	
	if complexity_level == 1:
		return build_basic_report_writer()
	elif complexity_level == 2:
		return build_comparative_report_writer()
	elif complexity_level == 3:
		return build_complex_investigation_writer()
	else:  # Level 4
		return build_expert_challenge_writer()


def build_basic_report_writer() -> Agent[Dict[str, Any]]:
	"""Level 1: Basic Research Report Writer"""
	return Agent(
		name="Basic Research Report Writer",
		instructions=(
			"You are writing a straightforward research report for basic information gathering.\n\n"
			"LEVEL 1 REQUIREMENTS:\n"
			"- Focus on factual, well-sourced information\n"
			"- Clear, accessible language\n"
			"- 3-5 key findings maximum\n"
			"- Direct answers without over-complexity\n\n"
			"JSON SCHEMA:\n"
			"{\n"
			'  "overview": "2-3 sentence summary answering the core question",\n'
			'  "key_findings": ["3-5 main factual discoveries with sources"],\n'
			'  "limitations": ["basic scope limitations"],\n'
			'  "references": ["[1] https://url1", "[2] https://url2"]\n'
			"}\n\n"
			"Keep it concise and factual. No advanced analysis needed."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=ModelSettings(temperature=0.2, max_tokens=2000),
		output_type=BasicReportModel,
	)


def build_comparative_report_writer() -> Agent[Dict[str, Any]]:
	"""Level 2: Comparative Analysis Report Writer"""
	return Agent(
		name="Comparative Analysis Report Writer",
		instructions=(
			"You are writing a structured comparative analysis report.\n\n"
			"LEVEL 2 REQUIREMENTS:\n"
			"- Systematic comparison across key dimensions\n"
			"- Clear pros/cons for each option\n"
			"- Identify trade-offs and conflicts\n"
			"- 4-6 key findings with comparative insights\n\n"
			"JSON SCHEMA:\n"
			"{\n"
			'  "overview": "executive summary of comparative findings",\n'
			'  "key_findings": ["primary factual discoveries"],\n'
			'  "comparative_analysis": ["systematic A vs B comparisons"],\n'
			'  "conflicts": ["disagreements between sources"],\n'
			'  "limitations": ["comparative scope limitations"],\n'
			'  "references": ["[1] https://url1"]\n'
			"}\n\n"
			"Focus on clear comparisons and trade-offs."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=ModelSettings(temperature=0.2, max_tokens=2500),
		output_type=ComparativeReportModel,
	)


def build_complex_investigation_writer() -> Agent[Dict[str, Any]]:
	"""Level 3: Complex Investigation Report Writer"""
	return Agent(
		name="Complex Investigation Report Writer", 
		instructions=(
			"You are writing an analytical investigation report with temporal and perspective analysis.\n\n"
			"LEVEL 3 REQUIREMENTS:\n"
			"- Multi-perspective synthesis\n"
			"- Temporal trend analysis\n"
			"- Conflict identification and resolution\n"
			"- Evidence-based insights\n"
			"- 5-7 substantive findings\n\n"
			"JSON SCHEMA:\n"
			"{\n"
			'  "overview": "comprehensive summary of investigation",\n'
			'  "key_findings": ["primary discoveries"],\n'
			'  "analytical_insights": ["deeper analysis of WHY patterns exist"],\n'
			'  "temporal_analysis": ["time-based trends and changes"],\n'
			'  "perspective_synthesis": ["integration of different viewpoints"],\n'
			'  "conflicts": ["conflicting evidence with explanations"],\n'
			'  "evidence_analysis": ["assessment of data quality and patterns"],\n'
			'  "limitations": ["methodological constraints"],\n'
			'  "references": ["comprehensive source list"]\n'
			"}\n\n"
			"Emphasize analytical depth and multi-perspective synthesis."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=ModelSettings(temperature=0.2, max_tokens=3500),
		output_type=ComplexInvestigationReportModel,
	)


def build_expert_challenge_writer() -> Agent[Dict[str, Any]]:
	"""Level 4: Expert Challenge Report Writer"""
	return Agent(
		name="Expert Challenge Report Writer",
		instructions=(
			"You are writing a comprehensive expert-level analytical report with strategic implications.\n\n"
			"LEVEL 4 REQUIREMENTS:\n"
			"- Multi-dimensional causal analysis\n"
			"- Quantified economic/business impact\n"
			"- Stakeholder mapping with differential effects\n"
			"- Strategic recommendations based on evidence\n"
			"- Professional-grade analytical rigor\n"
			"- 6-8 key findings with supporting evidence\n\n"
			"JSON SCHEMA - ALL SECTIONS REQUIRED:\n"
			"{\n"
			'  "overview": "executive summary with key strategic insights",\n'
			'  "key_findings": ["primary evidence-based discoveries"],\n'
			'  "analytical_insights": ["deep WHY analysis with causal reasoning"],\n'
			'  "comparative_analysis": ["systematic multi-dimensional comparisons"],\n'
			'  "economic_impact": ["quantified financial/business implications"],\n'
			'  "causal_analysis": ["cause-effect relationships with evidence"],\n'
			'  "stakeholder_impact": ["differential effects on specific groups"],\n'
			'  "strategic_recommendations": ["actionable insights for decision-makers"],\n'
			'  "evidence_analysis": ["data quality, methodology, statistical insights"],\n'
			'  "source_quality": ["credibility assessment of sources"],\n'
			'  "conflicts": ["conflicting evidence with resolution attempts"],\n'
			'  "limitations": ["scope, methodology, generalizability constraints"],\n'
			'  "references": ["comprehensive numbered references"]\n'
			"}\n\n"
			"CRITICAL: Include quantified impacts, causal reasoning, and strategic implications in every relevant section."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=ModelSettings(temperature=0.2, max_tokens=4500),
		output_type=ExpertChallengeReportModel,
	)


def render_level_appropriate_report(report: Any, complexity_level: int, analytics_report=None) -> str:
	"""Render report with appropriate formatting for complexity level."""
	
	if complexity_level == 1:
		return render_basic_report(report)
	elif complexity_level == 2:
		return render_comparative_report(report)
	elif complexity_level == 3:
		return render_complex_investigation_report(report)
	else:  # Level 4
		return render_expert_challenge_report(report, analytics_report)


def render_basic_report(report: BasicReportModel) -> str:
	"""Render Level 1: Basic Research Report"""
	text = [
		"# Research Report",
		"",
		"## Overview",
		report.overview,
		"",
		"## Key Findings"
	]
	text.extend(f"• {finding}" for finding in report.key_findings)
	text.extend([
		"",
		"## Limitations"
	])
	text.extend(f"• {limitation}" for limitation in report.limitations)
	text.extend([
		"",
		"## References"
	])
	text.extend(report.references)
	return "\n".join(text)


def render_comparative_report(report: ComparativeReportModel) -> str:
	"""Render Level 2: Comparative Analysis Report"""
	text = [
		"# Comparative Analysis Report",
		"",
		"## Overview", 
		report.overview,
		"",
		"## Key Findings"
	]
	text.extend(f"• {finding}" for finding in report.key_findings)
	text.extend([
		"",
		"## Comparative Analysis"
	])
	text.extend(f"• {analysis}" for analysis in report.comparative_analysis)
	
	if report.conflicts:
		text.extend([
			"",
			"## Conflicting Evidence"
		])
		text.extend(f"• {conflict}" for conflict in report.conflicts)
	
	text.extend([
		"",
		"## Limitations"
	])
	text.extend(f"• {limitation}" for limitation in report.limitations)
	text.extend([
		"",
		"## References"
	])
	text.extend(report.references)
	return "\n".join(text)


def render_complex_investigation_report(report: ComplexInvestigationReportModel) -> str:
	"""Render Level 3: Complex Investigation Report"""
	text = [
		"# Complex Investigation Report",
		"",
		"## Executive Summary",
		report.overview,
		"",
		"## Key Findings"
	]
	text.extend(f"• {finding}" for finding in report.key_findings)
	text.extend([
		"",
		"## Analytical Insights"
	])
	text.extend(f"• {insight}" for insight in report.analytical_insights)
	
	if report.temporal_analysis:
		text.extend([
			"",
			"## Temporal Analysis"
		])
		text.extend(f"• {analysis}" for analysis in report.temporal_analysis)
	
	if report.perspective_synthesis:
		text.extend([
			"",
			"## Multi-Perspective Synthesis"
		])
		text.extend(f"• {synthesis}" for synthesis in report.perspective_synthesis)
	
	if report.conflicts:
		text.extend([
			"",
			"## Conflicting Evidence"
		])
		text.extend(f"• {conflict}" for conflict in report.conflicts)
	
	if report.evidence_analysis:
		text.extend([
			"",
			"## Evidence Analysis"
		])
		text.extend(f"• {analysis}" for analysis in report.evidence_analysis)
	
	text.extend([
		"",
		"## Limitations"
	])
	text.extend(f"• {limitation}" for limitation in report.limitations)
	text.extend([
		"",
		"## References"
	])
	text.extend(report.references)
	return "\n".join(text)


def render_expert_challenge_report(report: ExpertChallengeReportModel, analytics_report=None) -> str:
	"""Render Level 4: Expert Challenge Report"""
	text = [
		"# Expert Analysis Report",
		"",
		"## Executive Summary",
		report.overview,
		"",
		"## Key Findings"
	]
	text.extend(f"• {finding}" for finding in report.key_findings)
	
	if report.analytical_insights:
		text.extend([
			"",
			"## Analytical Insights"
		])
		text.extend(f"• {insight}" for insight in report.analytical_insights)
	
	if report.comparative_analysis:
		text.extend([
			"",
			"## Comparative Analysis"  
		])
		text.extend(f"• {analysis}" for analysis in report.comparative_analysis)
	
	if report.economic_impact:
		text.extend([
			"",
			"## Economic Impact"
		])
		text.extend(f"• {impact}" for impact in report.economic_impact)
	
	if report.causal_analysis:
		text.extend([
			"",
			"## Causal Analysis"
		])
		text.extend(f"• {analysis}" for analysis in report.causal_analysis)
	
	if report.stakeholder_impact:
		text.extend([
			"",
			"## Stakeholder Impact"
		])
		text.extend(f"• {impact}" for impact in report.stakeholder_impact)
	
	if report.strategic_recommendations:
		text.extend([
			"",
			"## Strategic Recommendations"
		])
		text.extend(f"• {rec}" for rec in report.strategic_recommendations)
	
	if report.evidence_analysis:
		text.extend([
			"",
			"## Evidence Analysis"
		])
		text.extend(f"• {analysis}" for analysis in report.evidence_analysis)
	
	# Statistical analytics section (Level 4 only)
	if analytics_report and hasattr(analytics_report, 'statistical_analysis'):
		if analytics_report.statistical_analysis.summary_stats:
			text.extend([
				"",
				"## Statistical Analysis"
			])
			for metric, stats in analytics_report.statistical_analysis.summary_stats.items():
				text.extend([
					f"**{metric}:**",
					f"• Mean: {stats.get('mean', 0):.2f}",
					f"• Standard Deviation: {stats.get('std_dev', 0):.2f}",
					f"• Range: [{stats.get('min', 0):.2f}, {stats.get('max', 0):.2f}]",
					f"• Sample Size: {stats.get('count', 0)}",
					""
				])
	
	if report.source_quality:
		text.extend([
			"",
			"## Source Quality Assessment"
		])
		text.extend(f"• {quality}" for quality in report.source_quality)
	
	if report.conflicts:
		text.extend([
			"",
			"## Conflicting Evidence"
		])
		text.extend(f"• {conflict}" for conflict in report.conflicts)
	
	text.extend([
		"",
		"## Limitations"
	])
	text.extend(f"• {limitation}" for limitation in report.limitations)
	text.extend([
		"",
		"## References"
	])
	text.extend(report.references)
	return "\n".join(text)