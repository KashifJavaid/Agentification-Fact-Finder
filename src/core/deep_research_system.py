from __future__ import annotations

import os
import asyncio
import time
from typing import Dict, Any, List, Callable, Optional
import re

from agents import Agent, Runner, Trace, ModelSettings, trace
from agents import StopAtTools, input_guardrail, output_guardrail
from agents.guardrail import GuardrailFunctionOutput
from agents.run_context import RunContextWrapper
from dotenv import load_dotenv
from agents import RunHooks, AgentHooks
from agents.exceptions import ModelBehaviorError
from ..writers.report_writer import build_report_writer, ReportModel
from ..models.query_classifier import classify_query_complexity, classify_query_complexity_async, get_level_config, quick_classify_complexity
from ..writers.adaptive_report_writer import build_level_appropriate_report_writer, render_level_appropriate_report

from ..tools.search_tools import _search_web_impl
from ..agents.research_agents import build_team_agents_as_tools
from ..agents.planning_agent import build_planning_agent, build_strategic_thinking_agent, build_enhanced_planning_agent, TaskPlan, Task, StrategicThinking
from ..tools.quality import rate_source
from ..models.citation_manager import CitationStore
from ..agents.synthesis_agent import build_conflict_detector, build_synthesis_agent, build_evidence_extractor, build_analytical_reasoning_agent
from ..models.evidence import EvidenceTable
from .settings import build_model_settings, get_flag, get_int, get_model_string
from ..agents.data_analytics_agent import build_data_analytics_agent, analyze_evidence_data, create_forecast_analysis, DataAnalyticsReport


# Load environment
load_dotenv()


# Guardrails (simple examples)
@input_guardrail(name="require_non_empty_input")
def require_non_empty_input(context: Any, agent: Any, text_input: Any) -> GuardrailFunctionOutput:
	# For testing, never tripwire; just record info
	is_empty = not text_input or (isinstance(text_input, str) and not text_input.strip()) or (
		isinstance(text_input, list) and len(text_input) == 0
	)
	return GuardrailFunctionOutput(output_info={"empty": is_empty}, tripwire_triggered=False)


@output_guardrail(name="limit_length")
def limit_length(context: Any, agent: Any, text_output: Any) -> GuardrailFunctionOutput:
	truncated = None
	if isinstance(text_output, str) and len(text_output) > 4000:
		truncated = text_output[:4000] + "..."
		# We cannot mutate output here; we just report info and do not tripwire.
	return GuardrailFunctionOutput(output_info={"truncated": truncated is not None}, tripwire_triggered=False)


def _parse_bool(value: str | None, default: bool) -> bool:
	if value is None:
		return default
	return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _dynamic_instructions(ctx: RunContextWrapper[Dict[str, Any]], agent: Agent[Dict[str, Any]]) -> str:
	base = (
		"You are a helpful research agent. When answering: "
		"1) Think step-by-step, 2) Use tools like search_web when needed, "
		"3) Provide short, clear answers, and cite URLs inline."
	)
	context = ctx.context or {}
	profile = context.get("user_profile") or {}
	name = profile.get("name")
	city = profile.get("city")
	topic = profile.get("topic")
	style_hint = os.getenv("INSTRUCTION_STYLE")
	persona = ""
	if name or city or topic:
		if style_hint == "conversational":
			persona = f" You're chatting with {name or 'your friend'} from {city or 'their city'} who's interested in {topic or 'various topics'}. Make it personal and engaging!"
		else:
			persona = f" You are helping {name or 'the user'} from {city or 'their city'} who likes {topic or 'general topics'}."

	last_input = str(context.get("last_input") or "").lower()
	history = context.get("history") or []
	extra = []
	# Generic follow-up intents → continue previous topic
	followup_markers = [
		# depth/continuation
		"more", "deeper", "deep dive", "go deeper", "expand", "elaborate", "details", "drill down",
		# examples/evidence/links
		"examples", "example", "case study", "case studies", "use cases", "scenarios",
		"evidence", "proof", "support", "back up", "back it up",
		"links", "provide links", "citations", "references", "sources", "source list",
		"papers", "reports", "studies", "whitepaper", "white paper",
		# numbers/data
		"data", "figures", "numbers", "stats", "statistics", "metrics", "benchmarks", "kpis",
		# structure/visuals
		"table", "chart", "matrix", "summary table",
		# comparison/contrast
		"compare", "comparison", "contrast", "vs", "versus",
		# recency/updates
		"latest", "recent", "update", "2024", "2025",
		# critique/limits
		"limitations", "risks", "caveats", "assumptions",
	]
	if any(m in last_input for m in followup_markers) and history:
		last_topic = str(history[-1].get("question") or "").strip()
		if last_topic:
			extra.append(
				f"If the user's message is vague or says 'more/deeper/examples', assume it refers to the previous topic: '{last_topic}'. Continue research without asking for clarification unless absolutely necessary."
			)
	# Depth/summary tuning
	if "deeper" in last_input or "expand" in last_input:
		extra.append("Search deeper: expand breadth of sources and add at least 5 links.")
	if "summarise" in last_input or "summarize" in last_input:
		extra.append("Summarise concisely in 3 sentences with bullet-point links.")

	if style_hint == "three_sentences_plus_links":
		extra.append("Answer in 3 sentences followed by bullet-point links.")
	elif style_hint == "conversational":
		extra.append("Use a warm, conversational tone like talking to a friend. Start with engaging phrases like 'Here's what I found...' or 'This is really interesting...' and include personal touches that relate to the user's interests.")

	return base + persona + (" " + " ".join(extra) if extra else "")


def build_lead_agent() -> Agent[Dict[str, Any]]:
	# Use shared settings (honors UI env)
	settings = build_model_settings()
	model_name = get_model_string()
	# Team mode toggle
	team_mode = get_flag(["TEAM_MODE", "MULTI_AGENT"], True)
	tools = []
	handoffs = []
	if team_mode:
		team = build_team_agents_as_tools()
		tools = [team["fact_finder_tool"]]
		handoffs = [team["summarizer_handoff"], team["writer_handoff"]]

	lead = Agent(
		name="Lead Fact Finder Agent",
		instructions=_dynamic_instructions,
		model=model_name,
		model_settings=settings,
		tools=tools,
		handoffs=handoffs,
		input_guardrails=[require_non_empty_input],
		output_guardrails=[limit_length],
	)
	return lead


async def _run_phase3_parallel(question: str, context: Dict[str, Any], status_callback: Optional[Callable[[str], None]] = None) -> str:
	def emit(msg: str) -> None:
		print(msg)  # CLI commentary
		if status_callback:
			status_callback(msg)

	# Classify query complexity and adapt research parameters
	emit("🎯 **Query Classifier Agent** - Analyzing question complexity...")
	try:
		complexity_assessment = await classify_query_complexity_async(question, context)
	except Exception as e:
		# Fallback to quick classification if full classification fails
		emit("🎯 *Using quick classification due to async context...*")
		level = quick_classify_complexity(question)
		from ..models.query_classifier import QueryComplexityAssessment
		complexity_assessment = QueryComplexityAssessment(
			complexity_level=level,
			reasoning=f"Quick pattern-based classification (Level {level})",
			research_objectives=[],
			comparison_elements=[],
			temporal_scope="",
			stakeholders=[],
			analytical_dimensions=[],
			recommended_approach=f"Level {level} research approach"
		)
	level_config = get_level_config(complexity_assessment.complexity_level)
	
	emit(f"📊 *Query Complexity: Level {complexity_assessment.complexity_level}* - {complexity_assessment.reasoning}")
	emit(f"🔧 *Research Configuration:* {level_config['max_sources']} sources, {level_config['target_tasks']} tasks, depth {level_config['search_depth']}")
	
	# Apply complexity-based configuration
	planning_enabled = get_flag(["PLANNING_ENABLED"], True) if level_config.get('enable_strategic_thinking', False) else False
	evidence_enabled = get_flag(["EVIDENCE_ENABLED"], True) if level_config.get('enable_analytics', False) else False
	team_mode = get_flag(["TEAM_MODE", "MULTI_AGENT"], True)
	
	# Override depth and task limits based on complexity
	original_depth = get_int(["DEPTH"], 4)
	complexity_depth = level_config['search_depth']
	target_tasks = level_config['target_tasks']
	max_sources = level_config['max_sources']

	if planning_enabled:
		# Strategic thinking phase with streaming display
		emit("🧠 **Strategic Thinker Agent** - Starting analysis...")
		time.sleep(0.5)
		
		emit("💭 *Strategic Thinker: Analyzing the research domain and identifying key experts...*")
		time.sleep(1.0)
		
		strategic_thinker = build_strategic_thinking_agent()
		strategy_result = Runner.run(starting_agent=strategic_thinker, input=question, context=context, max_turns=2)
		if asyncio.iscoroutine(strategy_result):
			strategy_result = await strategy_result
		strategy: StrategicThinking = strategy_result.final_output
		
		# Stream the thinking results progressively
		emit("🔬 *Strategic Thinker: Identifying key researchers in this field...*")
		time.sleep(0.8)
		if strategy.key_researchers:
			emit(f"   ✓ **Key Researchers:** {', '.join(strategy.key_researchers[:5])}")
		else:
			emit("   ⚠ Strategic Thinker: No specific researchers identified")
		time.sleep(0.5)
		
		emit("📚 *Strategic Thinker: Looking for important studies and datasets...*")
		time.sleep(0.8)
		if strategy.important_studies:
			emit(f"   ✓ **Important Studies:** {', '.join(strategy.important_studies[:3])}")
		else:
			emit("   ⚠ Strategic Thinker: No specific studies identified")
		time.sleep(0.5)
		
		emit("🏛️ *Strategic Thinker: Identifying authoritative data sources...*")
		time.sleep(0.8)
		if strategy.data_sources:
			emit(f"   ✓ **Data Sources:** {', '.join(strategy.data_sources[:5])}")
		else:
			emit("   → Strategic Thinker: Using general sources")
		time.sleep(0.5)
		
		emit("🎯 *Strategic Thinker: Developing search strategy...*")
		time.sleep(1.0)
		emit(f"   ✓ **Strategy:** {strategy.search_strategy}")
		time.sleep(0.5)
		
		emit("🧠 *Strategic Thinker: Identifying domain-specific expertise...*")
		time.sleep(0.8)
		if strategy.domain_expertise:
			emit(f"   ✓ **Domain Terms:** {', '.join(strategy.domain_expertise[:5])}")
		else:
			emit("   → Strategic Thinker: Using general terminology")
		time.sleep(0.5)
		
		emit("✅ **Strategic Thinker Agent** - Analysis complete!")
		time.sleep(0.3)
		
		# Enhanced planning using strategic insights
		emit("📋 **Enhanced Planner Agent** - Creating targeted research plan...")
		enhanced_planner = build_enhanced_planning_agent()
		strategy_context = {**context, "strategy": strategy}
		plan_input = f"Research question: {question}\n\nStrategic insights:\n- Key researchers: {', '.join(strategy.key_researchers[:5])}\n- Important studies: {', '.join(strategy.important_studies[:3])}\n- Data sources: {', '.join(strategy.data_sources[:5])}\n- Strategy: {strategy.search_strategy}\n- Domain terms: {', '.join(strategy.domain_expertise[:5])}"
		
		plan_result = Runner.run(starting_agent=enhanced_planner, input=plan_input, context=strategy_context, max_turns=3)
		if asyncio.iscoroutine(plan_result):
			plan_result = await plan_result
		plan: TaskPlan = plan_result.final_output
		emit("✅ **Enhanced Planner Agent** - Research plan ready!")
	else:
		plan = TaskPlan(tasks=[])

	# Heuristic expansion to improve planning quality
	def _generate_tasks_from_question(q: str, target: int) -> List[Task]:
		q_clean = q.strip()
		lower = q_clean.lower()
		tasks: List[Task] = []
		# Optional plan hints from UI
		hints = (context or {}).get("plan_hints") or {}
		# Extract comparison sides if present
		sides: List[str] = []
		parts = re.split(r"\s+(?:vs|versus)\s+", q_clean, flags=re.IGNORECASE)
		if len(parts) >= 2:
			sides = [parts[0].strip(), parts[1].strip()]
		# Extract years/ranges
		years = re.findall(r"(19|20)\d{2}", q_clean)
		has_year = len(years) >= 1
		# Common axes (metrics-focused)
		axes = []
		if any(k in lower for k in ["productivity", "output"]):
			axes.append("productivity")
		if any(k in lower for k in ["satisfaction", "happiness", "wellbeing", "morale"]):
			axes.append("employee satisfaction")
		if not axes:
			axes = ["benefits", "risks", "costs", "adoption rates", "trends"]
		if isinstance(hints.get("axes"), list) and hints.get("axes"):
			axes = [str(a) for a in hints.get("axes") if str(a).strip()][:6]
		axis_to_metrics = {
			"productivity": ["output per worker", "throughput", "utilization", "OKRs"],
			"employee satisfaction": ["eNPS", "turnover", "burnout", "engagement"],
			"costs": ["TCO", "opex", "capex", "ROI"],
			"adoption rates": ["market share", "penetration", "growth %"],
			"trends": ["YoY change", "forecasts", "projections"],
			"benefits": ["advantages", "efficiency gains"],
			"risks": ["limitations", "security", "compliance"],
		}
		# Stakeholders
		stakeholders = []
		if any(k in lower for k in ["smb", "small", "startup"]):
			stakeholders.append("SMBs")
		if any(k in lower for k in ["large", "enterprise", "corporation"]):
			stakeholders.append("Large enterprises")
		if not stakeholders:
			stakeholders = ["consumers", "businesses", "regulators"]
		if isinstance(hints.get("stakeholders"), list) and hints.get("stakeholders"):
			stakeholders = [str(s) for s in hints.get("stakeholders") if str(s).strip()][:4]

		# Geographies (simple heuristic)
		geos = []
		if any(k in lower for k in ["us", "usa", "america", "united states"]):
			geos.append("US")
		if any(k in lower for k in ["uk", "united kingdom", "britain", "england"]):
			geos.append("UK")
		if any(k in lower for k in ["eu", "europe", "germany", "france", "spain", "italy"]):
			geos.append("EU")
		if any(k in lower for k in ["india", "china", "japan", "singapore", "australia"]):
			geos.append("APAC")
		if not geos:
			geos = ["Global"]
		if isinstance(hints.get("geos"), list) and hints.get("geos"):
			geos = [str(g) for g in hints.get("geos") if str(g).strip()][:4]
		# Build candidate task titles
		candidates: List[str] = []
		if sides:
			candidates.append(f"{sides[0]} vs {sides[1]} comparison")
			for s in sides:
				for ax in axes:
					for g in geos[:2]:
						candidates.append(f"{s} {ax} in {g}")
		else:
			for st in stakeholders[:2]:
				for ax in axes:
					for g in geos[:2]:
						candidates.append(f"{st} {ax} in {g}")
		# Timeframe variants
		if has_year:
			candidates.extend([f"{c} 2020-2025" for c in candidates[:3]])
		# De-duplicate
		seen = set()
		for title in candidates:
			key = title.lower()
			if key in seen:
				continue
			seen.add(key)
			# Add metric and domain hints for better retrieval
			metric_hints = []
			for ax in axes:
				metric_hints.extend(axis_to_metrics.get(ax, [])[:1])
			domain_hints = ["site:.gov", "site:.edu", "site:worldbank.org", "site:oecd.org"]
			if isinstance(hints.get("metric_hints"), list) and hints.get("metric_hints"):
				metric_hints = [str(m) for m in hints.get("metric_hints") if str(m).strip()] + metric_hints
			if isinstance(hints.get("domain_hints"), list) and hints.get("domain_hints"):
				domain_hints = [str(d) for d in hints.get("domain_hints") if str(d).strip()] + domain_hints
			query_variants = [
				f"{title} {q_clean} {' '.join(metric_hints[:1])}",
				f"{title} {q_clean} statistics {domain_hints[0]}",
			]
			tasks.append(Task(description=title, queries=query_variants[:2]))
			if len(tasks) >= target:
				break
		return tasks

	# Use complexity-based targets (already set above)
	# Override target tasks via hints only if not using complexity classification
	try:
		_hint_target = int(((context or {}).get("plan_hints") or {}).get("target_tasks") or 0)
		if _hint_target:
			target_tasks = max(2, min(_hint_target, max_sources // 2))  # Respect source limits
	except Exception:
		pass
	if len(getattr(plan, 'tasks', []) or []) < target_tasks:
		for t in _generate_tasks_from_question(question, target_tasks):
			plan.tasks.append(t)

	task_count = len(getattr(plan, 'tasks', []) or [])
	emit(f"🎯 **Research Plan Ready!** I've created {task_count} strategic research tasks:")
	time.sleep(0.3)
	
	for i, t in enumerate(getattr(plan, 'tasks', []) or [], start=1):
		task_desc = getattr(t, 'description', '')
		emit(f"📋 **Task {i}:** {task_desc}")
		time.sleep(0.2)
		
		queries = getattr(t, 'queries', [])[:2]  # Show fewer queries for cleaner display
		if queries:
			emit(f"   🔍 *I'll search for:* {queries[0]}")
			if len(queries) > 1:
				emit(f"   🔍 *And also:* {queries[1]}")
		time.sleep(0.3)

	# Execute queries in parallel via internal helper
	emit("🔍 **Fact Finder Agent** - Beginning parallel web searches...")
	time.sleep(0.3)
	
	async def do_query(q: str):
		emit(f"🔍 *Searching the web for:* {q}")
		# Adapt search count based on complexity level
		search_count = min(3, max_sources // max(1, target_tasks))  # Distribute sources across tasks
		return _search_web_impl(query=q, count=search_count)

	queries: List[str] = []
	for t in getattr(plan, 'tasks', []) or []:
		queries.extend(getattr(t, 'queries', []))

	results = await asyncio.gather(*(do_query(q) for q in queries)) if queries else []
	total_results = sum(len(getattr(r, 'results', []) or []) for r in results)
	emit(f"🎉 **Great!** I found {total_results} relevant sources across all searches")
	emit(f"✅ **Fact Finder Agent** - Ready to analyze this wealth of information!")
	time.sleep(0.3)

	# Build rated lines for evidence extraction
	emit("🏅 **Source Quality Assessor Agent** - Evaluating source credibility...")
	time.sleep(0.3)
	citations = CitationStore()
	rated_lines: List[str] = []
	for r in results:
		for item in getattr(r, 'results', []) or []:
			rating = rate_source(item.url)
			ref = citations.format_citation(item.url)
			rated_lines.append(f"- ({rating}) {item.title} {ref}: {item.url}")
	findings_text = "\n".join(rated_lines[:60])
	emit("✅ **Source Quality Assessor Agent** - Quality ratings complete!")
	time.sleep(0.3)

	# Conflicts - only run for complexity levels that enable conflicts
	conf_text = ""
	if level_config.get('enable_conflicts', False):
		emit("⚡ **Conflict Detector Agent** - Let me check if these sources agree with each other...")
		time.sleep(0.3)
		conf_agent = build_conflict_detector()
		conf_prompt = "Identify conflicts across these claims (use citations). Output plain bullets only.\n" + findings_text
		conf = Runner.run(conf_agent, input=conf_prompt, context=context, max_turns=3)
		if asyncio.iscoroutine(conf):
			conf = await conf
		conf_text = str(conf.final_output)
		emit("✅ **Conflict Detector Agent** - Found some interesting disagreements to highlight!")
		time.sleep(0.3)
	else:
		emit("⏭️ *Skipping conflict detection for basic research level*")

	# Evidence extraction
	evidence = EvidenceTable(items=[])
	if evidence_enabled:
		emit("📊 **Evidence Extractor Agent** - Now I'll extract key metrics and data points...")
		time.sleep(0.3)
		evid_agent = build_evidence_extractor()
		try:
			evid = Runner.run(evid_agent, input=findings_text, context=context, max_turns=3)
			if asyncio.iscoroutine(evid):
				evid = await evid
			evidence = evid.final_output if hasattr(evid, 'final_output') else EvidenceTable(items=[])
		except ModelBehaviorError:
			emit("📊 *Evidence Extractor: JSON invalid; retrying with stricter prompt...*")
			strict_findings = (
				"Return MINIFIED STRICT JSON ONLY matching schema {items: EvidenceItem[]}. No prose.\n"
				+ findings_text
			)
			try:
				evid = Runner.run(evid_agent, input=strict_findings, context=context, max_turns=2)
				if asyncio.iscoroutine(evid):
					evid = await evid
				evidence = evid.final_output if hasattr(evid, 'final_output') else EvidenceTable(items=[])
			except ModelBehaviorError:
				emit("⚠ **Evidence Extractor Agent** - Extraction failed; continuing without evidence table.")
				evidence = EvidenceTable(items=[])
		
		if evidence and hasattr(evidence, 'items') and evidence.items:
			emit("✅ **Evidence Extractor Agent** - Structured data table complete!")
		time.sleep(0.3)

	# Data Analytics & Statistical Analysis - only for levels that enable analytics
	analytics_report = None
	evidence_analysis = ""
	if evidence and hasattr(evidence, 'items') and evidence.items and level_config.get('enable_analytics', False):
		emit("📊 **Data Analytics & Modeling Agent** - Let me perform statistical analysis on this data...")
		time.sleep(0.3)
		
		# Python-based statistical analysis
		analytics_report = analyze_evidence_data(evidence.items)
		
		# AI-powered deeper analysis
		emit("🧠 *Data Analytics Agent: Running advanced pattern recognition...*")
		time.sleep(0.5)
		
		analytics_agent = build_data_analytics_agent()
		evidence_text = "\n".join([f"- {item.metric}: {item.value} ({item.timeframe or 'Unknown'}) from {item.source_url}" for item in evidence.items[:15]])
		analytics_prompt = f"""Analyze this research data for statistical insights, trends, and patterns:

{evidence_text}

Focus on:
1. Statistical trends and correlations
2. Notable patterns or anomalies  
3. Data quality assessment
4. Quantitative insights that support or challenge findings

Provide structured analysis following the DataAnalyticsReport schema."""
		
		try:
			analytics_result = Runner.run(analytics_agent, input=analytics_prompt, context=context, max_turns=3)
			if asyncio.iscoroutine(analytics_result):
				analytics_result = await analytics_result
			ai_analytics: DataAnalyticsReport = analytics_result.final_output
			
			# Merge Python and AI analysis
			if ai_analytics and hasattr(ai_analytics, 'key_insights'):
				evidence_analysis = "\n".join(ai_analytics.key_insights + analytics_report.key_insights)
			else:
				evidence_analysis = "\n".join(analytics_report.key_insights)
				
		except Exception as e:
			emit(f"📊 *Data Analytics Agent: AI analysis failed ({str(e)[:50]}), using Python analysis...*")
			evidence_analysis = "\n".join(analytics_report.key_insights)
		
		# Show detailed statistical insights
		if analytics_report.statistical_analysis.summary_stats:
			emit("📈 *Data Analytics Agent: Found statistical patterns in the data*")
			time.sleep(0.3)
			
			# Show summary statistics for each metric
			for metric, stats in list(analytics_report.statistical_analysis.summary_stats.items())[:3]:
				emit(f"📊 *{metric}:* μ={stats.get('mean', 0):.2f}, σ={stats.get('std_dev', 0):.2f}, n={stats.get('count', 0)}")
				time.sleep(0.2)
		else:
			emit("📊 *Data Analytics Agent: Limited quantitative data found - focusing on qualitative patterns*")
			time.sleep(0.3)
		
		if analytics_report.statistical_analysis.trends:
			emit("📈 *Data Analytics Agent: Analyzing trends and patterns...*")
			time.sleep(0.3)
			for trend in analytics_report.statistical_analysis.trends[:3]:
				emit(f"📊 *Trend detected:* {trend}")
				time.sleep(0.2)
		
		if analytics_report.statistical_analysis.outliers:
			emit("🔍 *Data Analytics Agent: Scanning for statistical anomalies...*")
			time.sleep(0.3)
			for outlier in analytics_report.statistical_analysis.outliers[:2]:
				emit(f"🔍 *Outlier found:* {outlier}")
				time.sleep(0.2)
		
		# Always show data quality assessment
		if analytics_report.data_quality_notes:
			emit("🔬 *Data Analytics Agent: Assessing data quality and reliability...*")
			time.sleep(0.3)
			for note in analytics_report.data_quality_notes[:2]:
				emit(f"⚠️ *Data Quality:* {note}")
				time.sleep(0.2)
		
		# Forecasting analysis
		forecast = create_forecast_analysis(evidence.items, question)
		if forecast and forecast.predictions:
			emit("🔮 *Data Analytics Agent: Generating forecasts based on trends...*")
			time.sleep(0.3)
			for prediction in forecast.predictions[:2]:
				emit(f"📈 *Forecast:* {prediction}")
				time.sleep(0.2)
		else:
			emit("🔮 *Data Analytics Agent: Insufficient time-series data for reliable forecasting*")
			time.sleep(0.3)
		
		# Show visualization recommendations
		if analytics_report.visualizations:
			emit("📈 *Data Analytics Agent: Recommending optimal data visualizations...*")
			time.sleep(0.3)
			for viz in analytics_report.visualizations[:2]:
				emit(f"📊 *Visualization:* {viz.chart_type.title()} chart for {viz.title}")
				time.sleep(0.2)
		
		emit("✅ **Data Analytics & Modeling Agent** - Statistical analysis complete!")
		time.sleep(0.3)

	# Synthesis with enhanced analysis - use appropriate synthesis based on complexity
	agent_pipeline = level_config.get('agent_pipeline', ['advanced_synthesis'])
	if 'advanced_synthesis' in agent_pipeline or 'analytical_reasoning' in agent_pipeline:
		emit("🧠 **Advanced Synthesis Agent** - Now I'll perform deep analytical synthesis...")
		time.sleep(0.3)
		syn_agent = build_synthesis_agent()
		syn_prompt = "Perform comprehensive analytical synthesis with causal reasoning and comparative analysis:\n" + findings_text
		syn = Runner.run(syn_agent, input=syn_prompt, context=context, max_turns=3)
		if asyncio.iscoroutine(syn):
			syn = await syn
		syn_text = str(syn.final_output)
		emit("✅ **Advanced Synthesis Agent** - Deep analytical insights complete!")
		time.sleep(0.3)
	elif 'basic_synthesis' in agent_pipeline:
		emit("🧠 **Basic Synthesis Agent** - Performing focused synthesis...")
		time.sleep(0.3)
		# Use simpler synthesis for basic research
		syn_text = f"Summary of findings from {len(rated_lines)} sources:\n" + findings_text[:1000]
		emit("✅ **Basic Synthesis Agent** - Focused synthesis complete!")
		time.sleep(0.3)
	else:
		syn_text = findings_text[:1000]  # Fallback

	# Critical Analysis & Reasoning - only for complex levels
	analytical_text = ""
	if 'analytical_reasoning' in agent_pipeline:
		emit("🎯 **Analytical Reasoning Agent** - Performing critical analysis and strategic assessment...")
		time.sleep(0.3)
		analytical_agent = build_analytical_reasoning_agent()
		
		# Prepare comprehensive input for analytical reasoning
		analytical_input = f"""RESEARCH QUESTION: {question}

SYNTHESIZED FINDINGS:
{syn_text}

EVIDENCE DATA:
{evidence_analysis if evidence_analysis else "Limited quantitative data available"}

CONFLICTS IDENTIFIED:
{conf_text}

Perform comprehensive analytical reasoning including:
1. Multi-dimensional analysis (business, economic, social, technological)
2. Causal analysis (what drives observed patterns)
3. Comparative analysis (if A vs B question)
4. Stakeholder impact assessment
5. Strategic implications and recommendations
"""
		
		analytical_result = Runner.run(analytical_agent, input=analytical_input, context=context, max_turns=4)
		if asyncio.iscoroutine(analytical_result):
			analytical_result = await analytical_result
		analytical_text = str(analytical_result.final_output)
		emit("✅ **Analytical Reasoning Agent** - Critical analysis and strategic insights complete!")
		time.sleep(0.3)
	else:
		emit("⏭️ *Skipping analytical reasoning for basic/comparative research level*")

	# Report writer (structured) with retries - use level-appropriate writer
	emit("📝 **Report Writer Agent** - Time for the final step - creating your comprehensive research report...")
	time.sleep(0.3)
	writer = build_level_appropriate_report_writer(complexity_assessment.complexity_level)
	
	# Format evidence table, analytics, and source quality for report
	evidence_section = ""
	analytics_section = ""
	source_quality_summary = ""
	if evidence and hasattr(evidence, 'items') and evidence.items:
		evidence_section = f"""
EVIDENCE TABLE:
{chr(10).join([f"• {item.metric}: {item.value} ({item.timeframe or 'Unknown'}) - {item.source_url}" for item in evidence.items[:8]])}

EVIDENCE ANALYSIS:
{evidence_analysis}
"""
		
		# Add statistical analytics section
		if analytics_report:
			stats_summary = []
			if analytics_report.statistical_analysis.summary_stats:
				for metric, stats in analytics_report.statistical_analysis.summary_stats.items():
					stats_summary.append(f"• {metric}: μ={stats.get('mean', 0):.2f}, σ={stats.get('std_dev', 0):.2f} (n={stats.get('count', 0)})")
			
			visualization_summary = []
			if analytics_report.visualizations:
				for viz in analytics_report.visualizations[:3]:
					visualization_summary.append(f"• {viz.chart_type.title()}: {viz.title} - {viz.description}")
			
			analytics_section = f"""
STATISTICAL ANALYSIS:
{chr(10).join(stats_summary)}

TRENDS & PATTERNS:
{chr(10).join([f"• {trend}" for trend in analytics_report.statistical_analysis.trends[:5]])}

OUTLIERS DETECTED:
{chr(10).join([f"• {outlier}" for outlier in analytics_report.statistical_analysis.outliers[:3]])}

RECOMMENDED VISUALIZATIONS:
{chr(10).join(visualization_summary)}

ANALYSIS CONFIDENCE: {analytics_report.statistical_analysis.confidence_level.upper()}
"""
		
		# Generate source quality summary
		quality_counts = {"High": 0, "Medium": 0, "Low": 0}
		for item in evidence.items:
			quality = getattr(item, 'quality', 'Unknown')
			if quality in quality_counts:
				quality_counts[quality] += 1
		
		total_sources = len(evidence.items)
		high_pct = int(quality_counts["High"] / total_sources * 100) if total_sources > 0 else 0
		medium_pct = int(quality_counts["Medium"] / total_sources * 100) if total_sources > 0 else 0
		low_pct = int(quality_counts["Low"] / total_sources * 100) if total_sources > 0 else 0
		
		source_quality_summary = f"""
SOURCE QUALITY ASSESSMENT:
• High quality sources (government, academic): {quality_counts["High"]} ({high_pct}%)
• Medium quality sources (industry, established media): {quality_counts["Medium"]} ({medium_pct}%)
• Low quality sources (blogs, forums): {quality_counts["Low"]} ({low_pct}%)
• Total sources evaluated: {total_sources}
"""
	
	report_input = f"""Create a comprehensive analytical research report using this data:

RESEARCH QUESTION: {question}

SYNTHESIZED FINDINGS:
{syn_text}

ANALYTICAL REASONING:
{analytical_text}

CONFLICTS:
{conf_text}
{evidence_section}
{analytics_section}
{source_quality_summary}
REFERENCES:
{citations.references_section()}

Create a comprehensive report with deep analytical insights, comparative analysis, causal reasoning, stakeholder impact assessment, and strategic recommendations. Format as JSON only."""

	def render_report(report: ReportModel) -> str:
		text = ["Overview:", report.overview, "", "Key Findings:"]
		text.extend(f"- {k}" for k in report.key_findings)
		text.append("")
		
		# Analytical Insights Section
		if hasattr(report, 'analytical_insights') and report.analytical_insights:
			text.append("Analytical Insights:")
			text.extend(f"- {i}" for i in report.analytical_insights)
			text.append("")
		
		# Comparative Analysis Section  
		if hasattr(report, 'comparative_analysis') and report.comparative_analysis:
			text.append("Comparative Analysis:")
			text.extend(f"- {c}" for c in report.comparative_analysis)
			text.append("")
			
		# Economic Impact Section
		if hasattr(report, 'economic_impact') and report.economic_impact:
			text.append("Economic Impact:")
			text.extend(f"- {e}" for e in report.economic_impact)
			text.append("")
			
		# Causal Analysis Section
		if hasattr(report, 'causal_analysis') and report.causal_analysis:
			text.append("Causal Analysis:")
			text.extend(f"- {c}" for c in report.causal_analysis)
			text.append("")
			
		# Stakeholder Impact Section
		if hasattr(report, 'stakeholder_impact') and report.stakeholder_impact:
			text.append("Stakeholder Impact:")
			text.extend(f"- {s}" for s in report.stakeholder_impact)
			text.append("")
			
		# Strategic Recommendations Section
		if hasattr(report, 'strategic_recommendations') and report.strategic_recommendations:
			text.append("Strategic Recommendations:")
			text.extend(f"- {r}" for r in report.strategic_recommendations)
			text.append("")
		
		# Evidence Analysis Section
		if hasattr(report, 'evidence_analysis') and report.evidence_analysis:
			text.append("Evidence Analysis:")
			text.extend(f"- {e}" for e in report.evidence_analysis)
			text.append("")
		
		# Source Quality Assessment Section
		if hasattr(report, 'source_quality') and report.source_quality:
			text.append("Source Quality Assessment:")
			text.extend(f"- {s}" for s in report.source_quality)
			text.append("")
		
		# Statistical Analytics Section
		if analytics_report and analytics_report.statistical_analysis.summary_stats:
			text.append("Statistical Analysis:")
			text.append("")
			for metric, stats in analytics_report.statistical_analysis.summary_stats.items():
				text.append(f"**{metric}:**")
				text.append(f"- Mean: {stats.get('mean', 0):.2f}")
				text.append(f"- Standard Deviation: {stats.get('std_dev', 0):.2f}")
				text.append(f"- Range: [{stats.get('min', 0):.2f}, {stats.get('max', 0):.2f}]")
				text.append(f"- Sample Size: {stats.get('count', 0)}")
				text.append("")
			
			if analytics_report.statistical_analysis.trends:
				text.append("**Trends & Patterns:**")
				text.extend(f"- {trend}" for trend in analytics_report.statistical_analysis.trends)
				text.append("")
			
			if analytics_report.statistical_analysis.outliers:
				text.append("**Statistical Outliers:**")
				text.extend(f"- {outlier}" for outlier in analytics_report.statistical_analysis.outliers)
				text.append("")
			
			if analytics_report.visualizations:
				text.append("**Recommended Visualizations:**")
				for viz in analytics_report.visualizations:
					text.append(f"- {viz.chart_type.title()}: {viz.title}")
					text.append(f"  *{viz.description}*")
				text.append("")
			
			text.append(f"**Analysis Confidence:** {analytics_report.statistical_analysis.confidence_level.upper()}")
			text.append("")

		# Evidence Table (properly formatted with quality ratings)
		if evidence and hasattr(evidence, 'items') and evidence.items:
			text.append("Evidence Table:")
			text.append("")
			text.append("| Metric | Value | Timeframe | Quality | Source |")
			text.append("|--------|-------|-----------|---------|--------|")
			for item in evidence.items[:10]:
				metric = getattr(item, 'metric', 'Unknown')
				value = getattr(item, 'value', 'Unknown') 
				timeframe = getattr(item, 'timeframe', None) or 'Unknown'
				quality = getattr(item, 'quality', 'Unknown')
				# Add quality indicator emoji
				quality_emoji = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(quality, "⚪")
				source = getattr(item, 'source_url', 'Unknown')[:25]
				text.append(f"| {metric} | {value} | {timeframe} | {quality_emoji} {quality} | {source}... |")
			text.append("")
		
		text.append("Conflicts:")
		text.extend(f"- {c}" for c in report.conflicts)
		text.append("")
		text.append("Limitations:")
		text.extend(f"- {l}" for l in report.limitations)
		text.append("")
		text.append("References:")
		text.extend(report.references)
		return "\n".join(text)

	for attempt in range(2):
		try:
			w = Runner.run(writer, input=report_input, context=context, max_turns=4)
			if asyncio.iscoroutine(w):
				w = await w
			report: ReportModel = w.final_output
			emit("✅ **Report Writer Agent** - Professional report complete!")
			return render_level_appropriate_report(report, complexity_assessment.complexity_level, analytics_report)
		except ModelBehaviorError as e:
			emit(f"📝 *Report Writer: JSON invalid ({str(e)[:100]}); retrying with stricter prompt...*")
			stricter_input = f"""CRITICAL: Return ONLY this JSON structure with no additional text:

{{"overview": "summary here", "key_findings": ["finding1", "finding2"], "conflicts": ["conflict1"], "limitations": ["limitation1"], "references": ["[1] url1"]}}

Use this data:
{syn_text[:500]}

Conflicts: {conf_text[:300]}"""
			try:
				w = Runner.run(writer, input=stricter_input, context=context, max_turns=1)
				if asyncio.iscoroutine(w):
					w = await w
				report: ReportModel = w.final_output
				emit("✅ **Report Writer Agent** - Report complete on retry!")
				return render_level_appropriate_report(report, complexity_assessment.complexity_level, analytics_report)
			except ModelBehaviorError as e2:
				emit(f"⚠ **Report Writer Agent** - Second retry failed: {str(e2)[:100]}; using fallback...")

	# Fallback
	emit("🔄 **System Fallback** - Creating minimal structured report...")
	fallback = ReportModel(
		overview="See synthesized findings and conflicts below.",
		key_findings=[line[2:].strip() for line in syn_text.splitlines() if line.strip().startswith("-")][:10],
		conflicts=[line[2:].strip() for line in conf_text.splitlines() if line.strip().startswith("-")][:10],
		limitations=["Automatic fallback used due to JSON validation error."],
		references=citations.references_section().splitlines()[1:],
	)
	return render_level_appropriate_report(fallback, complexity_assessment.complexity_level, analytics_report)

	# Fallback to Phase 3 summary
	emit("Summarizing findings…")
	team = build_team_agents_as_tools()
	lead = build_lead_agent()
	findings = []
	for r in results:
		for item in getattr(r, 'results', []) or []:
			findings.append(f"- {item.title}: {item.url}")
	prompt = "Summarize these findings and write a short answer with citations:\n" + "\n".join(findings[:20])

	res = Runner.run(starting_agent=lead, input=prompt, context=context, max_turns=4)
	if asyncio.iscoroutine(res):
		res = await res
	return str(res.final_output)


def main() -> None:
	from .providers import get_available_providers, get_available_models_with_structured_output, get_default_model, get_provider_display_name
	
	# Set optimal defaults for professional research (matching web app)
	if "TEAM_MODE" not in os.environ:
		os.environ["TEAM_MODE"] = "true"
	if "PLANNING_ENABLED" not in os.environ:
		os.environ["PLANNING_ENABLED"] = "true"
	if "EVIDENCE_ENABLED" not in os.environ:
		os.environ["EVIDENCE_ENABLED"] = "true"
	if "DEPTH" not in os.environ:
		os.environ["DEPTH"] = "4"
	if "PARALLEL_TOOL_CALLS" not in os.environ:
		os.environ["PARALLEL_TOOL_CALLS"] = "true"
	if "INSTRUCTION_STYLE" not in os.environ:
		os.environ["INSTRUCTION_STYLE"] = "conversational"
	if "MODEL_TEMPERATURE" not in os.environ:
		os.environ["MODEL_TEMPERATURE"] = "0.3"
	if "MODEL_MAX_TOKENS" not in os.environ:
		os.environ["MODEL_MAX_TOKENS"] = "800"
	
	# Check for available providers
	available_providers = get_available_providers()
	if not available_providers:
		print("❌ No AI providers configured!")
		print("Please set at least one API key in your .env file:")
		print("  - OPENAI_API_KEY (for OpenAI models)")
		print("  - ANTHROPIC_API_KEY (for Anthropic models)")
		print("  - GOOGLE_API_KEY or GEMINI_API_KEY (for Google models)")
		print("  - AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT (for Azure OpenAI)")
		return
	
	# Show available providers and models (only those that support structured output)
	available_models = get_available_models_with_structured_output()
	default_model = get_default_model()
	
	print(f"🤖 Agentification Fact Finder - Available Providers:")
	for provider in available_providers:
		provider_models = [m for m in available_models if m.provider == provider]
		print(f"  📡 {get_provider_display_name(provider)}: {len(provider_models)} models")
		for model in provider_models[:3]:  # Show first 3 models
			marker = "🔸" if model.id == default_model.id else "  "
			print(f"    {marker} {model.name} ({model.id})")
		if len(provider_models) > 3:
			print(f"    ... and {len(provider_models) - 3} more")
	
	print(f"\n🎯 Using: {default_model.name} ({default_model.id})")
	if os.getenv("AI_MODEL"):
		print("   (set via AI_MODEL environment variable)")
	else:
		print("   (auto-selected from available providers)")
	
	# Accept question from env, CLI flag, or interactive prompt
	question = os.getenv("DEMO_QUESTION")
	if not question:
		try:
			import argparse
			parser = argparse.ArgumentParser(description="Agentification Fact Finder (CLI)")
			parser.add_argument("-q", "--question", type=str, help="Research question to answer")
			parser.add_argument("-m", "--model", type=str, help="Model to use (e.g., gpt-4o, claude-3-5-sonnet-20241022)")
			parser.add_argument("--list-models", action="store_true", help="List all available models and exit")
			args = parser.parse_args()
			
			if args.list_models:
				print("\n📋 All Available Models:")
				for model in available_models:
					provider_name = get_provider_display_name(model.provider)
					print(f"  {model.id:<30} | {model.name:<25} | {provider_name}")
				return
			
			if args.model:
				from .providers import get_model_by_id
				selected_model = get_model_by_id(args.model)
				if selected_model:
					os.environ["AI_MODEL"] = selected_model.id
					print(f"🔄 Switched to: {selected_model.name} ({selected_model.id})")
				else:
					print(f"❌ Model '{args.model}' not found. Use --list-models to see available models.")
					return
			
			question = args.question
		except SystemExit:
			question = None
	if not question:
		try:
			question = input("\n💭 Enter your research question: ").strip()
		except EOFError:
			question = None
	if not question:
		print("No question provided. Exiting.")
		return

	context = {
		"user_profile": {"name": "Ali", "city": "Lahore", "topic": "AI"},
		"last_input": question,
	}

	planning_enabled = get_flag(["PLANNING_ENABLED"], True)
	evidence_enabled = get_flag(["EVIDENCE_ENABLED"], True)
	team_mode = get_flag(["TEAM_MODE"], True)

	async def _run_stream() -> None:
		class MyRunHooks(RunHooks[Dict[str, Any]]):
			async def on_llm_start(self, *args, **kwargs):
				try:
					agent = args[1] if len(args) > 1 else None
					print("[hooks] LLM start:", getattr(agent, 'name', 'agent'))
				except Exception:
					print("[hooks] LLM start")
			async def on_llm_end(self, *args, **kwargs):
				try:
					agent = args[1] if len(args) > 1 else None
					print("[hooks] LLM end:", getattr(agent, 'name', 'agent'))
				except Exception:
					print("[hooks] LLM end")
			async def on_tool_start(self, *args, **kwargs):
				try:
					tool = args[2] if len(args) > 2 else None
					print("[hooks] Tool start:", getattr(tool, 'name', 'tool'))
				except Exception:
					print("[hooks] Tool start")
			async def on_tool_end(self, *args, **kwargs):
				try:
					tool = args[2] if len(args) > 2 else None
					print("[hooks] Tool end:", getattr(tool, 'name', 'tool'))
				except Exception:
					print("[hooks] Tool end")

		if (planning_enabled and team_mode) or evidence_enabled:
			final = await _run_phase3_parallel(question, context)
			print("\n===== Final Answer =====\n")
			print(final)
			return

		with trace("DeepResearchRun"):
			stream = Runner.run_streamed(
				build_lead_agent(),
				input=question,
				context=context,
				max_turns=6,
				hooks=MyRunHooks(),
			)
			async for _ in stream.stream_events():
				pass

			print("\n===== Final Answer =====\n")
			print(stream.final_output)

	asyncio.run(_run_stream())


if __name__ == "__main__":
	main()
