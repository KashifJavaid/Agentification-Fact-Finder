from src.agents.planning_agent import build_planning_agent, TaskPlan
from agents import Runner


def test_planner_returns_taskplan(monkeypatch):
	agent = build_planning_agent()
	res = Runner.run(agent, input="Plan research about electric vs gas cars", max_turns=2)
	if hasattr(res, "__await__"):
		res = __import__("asyncio").get_event_loop().run_until_complete(res)  # fallback for CI
	plan = res.final_output
	assert isinstance(plan, TaskPlan)
	# allow empty tasks from model, but the object type must be correct
	assert hasattr(plan, "tasks")
