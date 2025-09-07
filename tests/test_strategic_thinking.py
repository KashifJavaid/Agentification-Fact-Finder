import pytest
from src.agents.planning_agent import build_strategic_thinking_agent, build_enhanced_planning_agent, StrategicThinking, TaskPlan


def test_strategic_thinking_agent_creation(monkeypatch):
	"""Test that strategic thinking agent can be created with proper configuration"""
	monkeypatch.setenv("OPENAI_API_KEY", "test-key")
	agent = build_strategic_thinking_agent()
	
	assert agent.name == "Strategic Thinker"
	assert agent.output_type == StrategicThinking
	assert "research strategist" in agent.instructions.lower()
	assert "key researchers" in agent.instructions
	assert "specific studies" in agent.instructions


def test_enhanced_planner_agent_creation(monkeypatch):
	"""Test that enhanced planner agent can be created with proper configuration"""
	monkeypatch.setenv("OPENAI_API_KEY", "test-key")
	agent = build_enhanced_planning_agent()
	
	assert agent.name == "Enhanced Planner"
	assert agent.output_type == TaskPlan
	assert "strategic thinking" in agent.instructions.lower()
	assert "specific researchers" in agent.instructions
	assert "Nick Bloom" in agent.instructions  # Example in instructions


def test_strategic_thinking_has_required_fields():
	"""Test StrategicThinking model has all required fields"""
	strategic = StrategicThinking(
		key_researchers=["Nick Bloom"],
		important_studies=["Stanford experiment"],
		data_sources=["BLS"],
		search_strategy="Target experts",
		domain_expertise=["productivity"]
	)
	
	assert strategic.key_researchers == ["Nick Bloom"]
	assert strategic.important_studies == ["Stanford experiment"]
	assert strategic.data_sources == ["BLS"]
	assert strategic.search_strategy == "Target experts"
	assert strategic.domain_expertise == ["productivity"]