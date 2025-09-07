import os
import pytest


@pytest.mark.asyncio
async def test_multi_agent_toggle(monkeypatch):
	monkeypatch.setenv("MULTI_AGENT", "true")
	from src.core.deep_research_system import build_lead_agent
	from agents.run_context import RunContextWrapper
	agent = build_lead_agent()
	ctx = RunContextWrapper({})
	tool_objs = await agent.get_all_tools(ctx)
	tool_names = [getattr(t, 'name', None) for t in tool_objs]
	# Expect the fact_finder tool present (as_tool name)
	assert any(name == 'fact_finder' for name in tool_names)
	# Expect handoffs present (summarize, write)
	handoff_names = [h.tool_name for h in getattr(agent, 'handoffs', [])]
	assert 'summarize' in handoff_names and 'write' in handoff_names
