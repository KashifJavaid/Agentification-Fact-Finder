import os
import pytest

from src.core.deep_research_system import build_lead_agent


def test_model_settings_env(monkeypatch):
	monkeypatch.setenv("MODEL_TEMPERATURE", "0.7")
	monkeypatch.setenv("MODEL_MAX_TOKENS", "500")
	monkeypatch.setenv("PARALLEL_TOOL_CALLS", "false")
	monkeypatch.setenv("OPENAI_API_KEY", "test-key")  # Required for provider availability
	agent = build_lead_agent()
	ms = agent.model_settings
	assert float(ms.temperature) == 0.7
	assert int(ms.max_tokens) == 500
	assert ms.parallel_tool_calls is False


def test_dynamic_instructions_persona(monkeypatch):
	monkeypatch.delenv("INSTRUCTION_STYLE", raising=False)
	monkeypatch.setenv("OPENAI_API_KEY", "test-key")  # Required for provider availability
	agent = build_lead_agent()
	# simulate the instructions call using the agent's function
	from agents.run_context import RunContextWrapper
	ctx = RunContextWrapper({"user_profile": {"name": "Ali", "city": "Lahore", "topic": "AI"}, "last_input": "deeper summarise"})
	instr_fn = agent.instructions
	text = instr_fn(ctx, agent)
	assert "helping Ali" in text
	assert "Search deeper" in text
	assert "Summarise" in text


def test_dynamic_instructions_style(monkeypatch):
	monkeypatch.setenv("INSTRUCTION_STYLE", "three_sentences_plus_links")
	monkeypatch.setenv("OPENAI_API_KEY", "test-key")  # Required for provider availability
	agent = build_lead_agent()
	from agents.run_context import RunContextWrapper
	ctx = RunContextWrapper({})
	text = agent.instructions(ctx, agent)
	assert "3 sentences" in text
