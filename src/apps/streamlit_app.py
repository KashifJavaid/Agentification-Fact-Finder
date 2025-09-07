import os
import sys
import asyncio
import inspect
import streamlit as st
from dotenv import load_dotenv
from agents import Runner

# Add the project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.core.deep_research_system import build_lead_agent, _run_phase3_parallel
from src.core.providers import get_available_models, get_available_models_with_structured_output, get_available_providers, get_default_model, get_provider_display_name, ModelConfig, ProviderType

load_dotenv()

st.set_page_config(page_title="Agentification Fact Finder", page_icon="🔎")
st.title("🔎 Agentification Fact Finder (OpenAI Agents SDK)")

if "history" not in st.session_state:
	st.session_state["history"] = []

with st.sidebar:
	st.subheader("AI Provider & Model")
	
	# Get available providers and models (only those that support structured output)
	available_providers = get_available_providers()
	available_models = get_available_models_with_structured_output()
	
	if not available_providers:
		st.error("No AI providers configured! Please set API keys in your .env file.")
		st.stop()
	
	# Provider selection
	provider_options = [(get_provider_display_name(p), p) for p in available_providers]
	provider_names = [name for name, _ in provider_options]
	
	# Get current provider from default model
	default_model = get_default_model()
	default_provider_index = 0
	for i, (_, provider) in enumerate(provider_options):
		if provider == default_model.provider:
			default_provider_index = i
			break
	
	selected_provider_name = st.selectbox(
		"Provider", 
		options=provider_names,
		index=default_provider_index
	)
	
	# Get the selected provider
	selected_provider = next(provider for name, provider in provider_options if name == selected_provider_name)
	
	# Model selection (filtered by provider)
	provider_models = [m for m in available_models if m.provider == selected_provider]
	model_options = [(f"{m.name} ({m.id})", m) for m in provider_models]
	model_names = [name for name, _ in model_options]
	
	# Get current model selection
	current_model_id = os.getenv("AI_MODEL")
	default_model_index = 0
	if current_model_id:
		for i, (_, model) in enumerate(model_options):
			if model.id == current_model_id:
				default_model_index = i
				break
	
	if model_options:
		selected_model_name = st.selectbox(
			"Model",
			options=model_names,
			index=default_model_index
		)
		selected_model = next(model for name, model in model_options if name == selected_model_name)
	else:
		st.error(f"No models available for {selected_provider_name}")
		st.stop()
	
	st.markdown("---")
	st.subheader("Model Settings")
	temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=float(os.getenv("MODEL_TEMPERATURE", "0.3")), step=0.1)
	max_tokens = st.number_input("Max tokens", min_value=1, max_value=min(selected_model.max_tokens, 8000), value=int(os.getenv("MODEL_MAX_TOKENS", "800")), step=50)
	# Parallel tool calls always enabled for optimal performance
	parallel_tools = True
	# Set optimal defaults for best research capabilities
	team_mode = True
	planning_enabled = True  
	evidence_enabled = True
	depth = 4
	style = "conversational"
	
	st.info("🚀 Optimized for professional research with all advanced features enabled")

	st.markdown("---")
	st.subheader("Personalization")
	profile_name = st.text_input("Your name", value=os.getenv("PROFILE_NAME", "Ali"))
	profile_city = st.text_input("Your city", value=os.getenv("PROFILE_CITY", "Lahore"))
	profile_topic = st.text_input("Your interests / topic", value=os.getenv("PROFILE_TOPIC", "AI"))

	# Optimal planning configuration  
	plan_axes = ["productivity","employee satisfaction","benefits","risks","costs","adoption rates","trends"]
	plan_stakeholders_text = "employees, managers, executives, customers"
	plan_geos = ["Global","US","UK","EU","APAC"]
	plan_metric_hints_text = "ROI, efficiency, satisfaction scores, retention rates"
	plan_domain_hints_text = "site:.gov, site:.edu, site:.org"
	plan_target_tasks = 8

	# Apply optimal settings to environment
	os.environ["AI_MODEL"] = selected_model.id
	os.environ["MODEL_TEMPERATURE"] = str(temperature)
	os.environ["MODEL_MAX_TOKENS"] = str(max_tokens)
	os.environ["PARALLEL_TOOL_CALLS"] = "true"
	os.environ["INSTRUCTION_STYLE"] = style
	os.environ["TEAM_MODE"] = "true"
	os.environ["PLANNING_ENABLED"] = "true" 
	os.environ["EVIDENCE_ENABLED"] = "true"
	os.environ["DEPTH"] = str(depth)
	os.environ["PROFILE_NAME"] = profile_name
	os.environ["PROFILE_CITY"] = profile_city
	os.environ["PROFILE_TOPIC"] = profile_topic
	
	# Show provider status
	if selected_model.provider == ProviderType.OPENAI:
		st.caption("Using OpenAI API")
	elif selected_model.provider == ProviderType.ANTHROPIC:
		st.caption("Using Anthropic API (Note: Currently requires OpenAI-compatible wrapper)")
	elif selected_model.provider == ProviderType.GOOGLE:
		st.caption("Using Google AI API (Note: Currently requires OpenAI-compatible wrapper)")
	elif selected_model.provider == ProviderType.AZURE:
		st.caption("Using Azure OpenAI API")

question = st.text_area("Enter your research question:", value=os.getenv("DEMO_QUESTION", "What is renewable energy?"), height=120)
run_btn = st.button("Run Research")

status_box = st.empty()
output_box = st.empty()


def run_query(q: str):
	context = {"user_profile": {"name": os.getenv("PROFILE_NAME", "Ali"), "city": os.getenv("PROFILE_CITY", "Lahore"), "topic": os.getenv("PROFILE_TOPIC", "AI")}, "last_input": q, "history": st.session_state["history"]}
	if os.getenv("PLANNING_ENABLED", "false").lower() in {"1","true","yes","y","on"}:
		plan_hints = {
			"axes": plan_axes,
			"stakeholders": [s.strip() for s in (plan_stakeholders_text or "").split(",") if s.strip()],
			"geos": plan_geos,
			"metric_hints": [m.strip() for m in (plan_metric_hints_text or "").split(",") if m.strip()],
			"domain_hints": [d.strip() for d in (plan_domain_hints_text or "").split(",") if d.strip()],
			"target_tasks": int(plan_target_tasks or 0),
		}
		context["plan_hints"] = plan_hints
	logs: list[str] = []

	def push(msg: str) -> None:
		logs.append(msg)
		status_box.markdown("\n".join(f"- {m}" for m in logs[-30:]))

	if (os.getenv("PLANNING_ENABLED", "true").lower() in {"1","true","yes","y","on"} and os.getenv("TEAM_MODE", "true").lower() in {"1","true","yes","y","on"}) or (os.getenv("EVIDENCE_ENABLED", "true").lower() in {"1","true","yes","y","on"}):
		final = asyncio.run(_run_phase3_parallel(q, context, status_callback=push))
		output_box.markdown(f"### Final Answer\n\n{final}")
		st.download_button("Download report", data=final, file_name="research_report.txt", mime="text/plain")
		st.session_state["history"].append({"question": q, "answer": final})
	else:
		agent = build_lead_agent()
		res = Runner.run(
			starting_agent=agent,
			input=q,
			context=context,
			max_turns=6,
		)
		if inspect.iscoroutine(res):
			res = asyncio.run(res)
		output_box.markdown(f"### Final Answer\n\n{res.final_output}")
		st.download_button("Download report", data=str(res.final_output), file_name="research_report.txt", mime="text/plain")
		st.session_state["history"].append({"question": q, "answer": str(res.final_output)})


if run_btn and question.strip():
	status_placeholder = st.empty()
	status_placeholder.info("Running agent…")
	run_query(question.strip())
	status_placeholder.success("✅ Response Complete")

# Follow-up UI
st.markdown("---")
st.subheader("Ask a follow-up")
follow_up = st.text_input("Your follow-up question", key="followup_q")
if st.button("Ask", key="ask_followup") and follow_up.strip():
	followup_status_placeholder = st.empty()
	followup_status_placeholder.info("Running agent…")
	# Include context from previous request in follow-up
	if st.session_state.get("history") and len(st.session_state["history"]) > 0:
		last_request = st.session_state["history"][-1].get("question", "")
		contextualized_followup = f"Based on the previous research request: '{last_request}', {follow_up.strip()}"
		run_query(contextualized_followup)
	else:
		run_query(follow_up.strip())
	followup_status_placeholder.success("✅ Response Complete")

# Conversation history (optional display)
if st.session_state["history"]:
	with st.expander("Conversation history"):
		for i, turn in enumerate(st.session_state["history"], start=1):
			st.markdown(f"**Q{i}:** {turn['question']}")
			st.markdown(f"**A{i}:** {turn['answer']}")
