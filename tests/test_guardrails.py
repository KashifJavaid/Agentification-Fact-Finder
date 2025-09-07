from agents.guardrail import GuardrailFunctionOutput
from src.core.deep_research_system import require_non_empty_input, limit_length


def test_input_guardrail_returns_output():
	out = require_non_empty_input.guardrail_function({}, None, " ")
	assert isinstance(out, GuardrailFunctionOutput)
	assert out.tripwire_triggered is False


def test_output_guardrail_returns_output():
	long_text = "x" * 5000
	out = limit_length.guardrail_function({}, None, long_text)
	assert isinstance(out, GuardrailFunctionOutput)
	assert out.tripwire_triggered is False
