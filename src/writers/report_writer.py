from __future__ import annotations

import os
from typing import Dict, Any, List
from agents import Agent, ModelSettings
from pydantic import BaseModel, Field


class ReportModel(BaseModel):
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


def build_report_writer() -> Agent[Dict[str, Any]]:
	return Agent(
		name="Professional Research Report Writer",
		instructions=(
			"You are a senior research report writer creating comprehensive analytical reports. Produce STRICT JSON only.\n\n"
			"REQUIRED JSON SCHEMA:\n"
			"{\n"
			'  "overview": "executive summary with key insights and implications (3-4 sentences)",\n'
			'  "key_findings": ["primary factual discoveries with quantified impacts"],\n'
			'  "analytical_insights": ["deep analytical conclusions about WHY patterns exist"],\n'
			'  "comparative_analysis": ["systematic A vs B comparisons across multiple dimensions"],\n'
			'  "economic_impact": ["specific financial implications, ROI, cost-benefit analysis"],\n'
			'  "causal_analysis": ["cause-effect relationships, not just correlations"],\n'
			'  "stakeholder_impact": ["differential impacts on specific stakeholder groups"],\n'
			'  "strategic_recommendations": ["actionable next steps based on analysis"],\n'
			'  "evidence_analysis": ["quantitative insights from data patterns"],\n'
			'  "source_quality": ["assessment of data reliability and biases"],\n'
			'  "conflicts": ["conflicting evidence and explanations for discrepancies"],\n'
			'  "limitations": ["methodology constraints and generalizability limits"],\n'
			'  "references": ["[1] https://url1", "[2] https://url2"]\n'
			"}\n\n"
			"ANALYTICAL REQUIREMENTS:\n"
			"- **Quantified Impact**: Include specific percentages, dollar amounts, ranges\n"
			"- **Causal Reasoning**: Explain WHY effects occur, not just WHAT happens\n"
			"- **Comparative Rigor**: For A vs B questions, systematically compare across business, financial, operational dimensions\n"
			"- **Stakeholder Specificity**: Name specific groups (SMBs vs Fortune 500, millennials vs boomers, etc.)\n"
			"- **Strategic Depth**: Connect findings to actionable business/policy implications\n"
			"- **Risk Assessment**: Include implementation challenges and unintended consequences\n\n"
			"QUALITY STANDARDS:\n"
			"- Each section should have 3-5 substantive points\n"
			"- Include specific metrics and timeframes where available\n"
			"- Distinguish between correlation and causation\n"
			"- Address data limitations and sampling biases\n"
			"- Provide forward-looking trajectory analysis\n\n"
			"Return ONLY valid JSON, no prose or markdown."
		),
		model=os.getenv("AI_MODEL", "gpt-4o"),
		model_settings=ModelSettings(temperature=0.2, max_tokens=4000, parallel_tool_calls=True),
		output_type=ReportModel,
	)
