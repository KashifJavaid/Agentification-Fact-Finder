from __future__ import annotations

import os
from agents import ModelSettings
from typing import Optional
from src.core.providers import get_default_model, get_model_by_id, ModelConfig, get_model_string_for_agents_sdk


def _parse_bool(value: str | None, default: bool) -> bool:
	if value is None:
		return default
	return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_flag(names: list[str], default: bool = False) -> bool:
	"""Return the first truthy boolean among env var aliases in `names`.
	Example: get_flag(["TEAM_MODE", "MULTI_AGENT"]) supports both names.
	"""
	for name in names:
		val = os.getenv(name)
		if val is not None:
			return _parse_bool(val, default)
	return default


def get_int(names: list[str], default: int) -> int:
	for name in names:
		val = os.getenv(name)
		if val is not None:
			try:
				return int(val)
			except Exception:
				pass
	return default


def get_current_model_config() -> ModelConfig:
	"""Get the currently configured model."""
	# Check for specific model setting
	model_id = os.getenv("AI_MODEL")
	if model_id:
		model = get_model_by_id(model_id)
		if model:
			return model
	
	# Fallback to default model
	return get_default_model()


def get_model_string() -> str:
	"""Get the model string for the current configuration."""
	model_config = get_current_model_config()
	return get_model_string_for_agents_sdk(model_config)


def build_model_settings(prefix: str | None = None) -> ModelSettings:
	"""Build ModelSettings from env.
	If prefix is provided, read {PREFIX}_TEMPERATURE and {PREFIX}_MAX_TOKENS first.
	Fallbacks: MODEL_TEMPERATURE, MODEL_MAX_TOKENS, then hard defaults.
	Also respects PARALLEL_TOOL_CALLS / TEAM_MODE settings where applicable.
	"""
	temp_env = f"{prefix}_TEMPERATURE" if prefix else "MODEL_TEMPERATURE"
	tokens_env = f"{prefix}_MAX_TOKENS" if prefix else "MODEL_MAX_TOKENS"
	
	# Get model config to use its max_tokens as default
	model_config = get_current_model_config()
	default_max_tokens = min(model_config.max_tokens, 4000)  # Cap at 4000 for safety
	
	temperature = float(os.getenv(temp_env, os.getenv("MODEL_TEMPERATURE", "0.3")))
	max_tokens = int(os.getenv(tokens_env, os.getenv("MODEL_MAX_TOKENS", str(default_max_tokens))))
	parallel_tool_calls = _parse_bool(os.getenv("PARALLEL_TOOL_CALLS", "true"), True)
	
	return ModelSettings(
		temperature=temperature,
		max_tokens=max_tokens,
		parallel_tool_calls=parallel_tool_calls,
	)
