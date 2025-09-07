from __future__ import annotations

import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum


class ProviderType(str, Enum):
    """Supported AI providers."""
    OPENAI = "openai"
    AZURE = "azure"


@dataclass
class ModelConfig:
    """Configuration for a specific model."""
    id: str
    name: str
    provider: ProviderType
    max_tokens: int
    supports_tools: bool = True
    supports_vision: bool = False
    supports_structured_output: bool = True
    
    def __str__(self) -> str:
        return f"{self.provider.value}:{self.name}"


# Available models per provider
PROVIDER_MODELS: Dict[ProviderType, List[ModelConfig]] = {
    ProviderType.OPENAI: [
        ModelConfig("gpt-4o", "GPT-4o", ProviderType.OPENAI, 128000, True, True, True),
        ModelConfig("gpt-4o-mini", "GPT-4o Mini", ProviderType.OPENAI, 128000, True, True, True),
        ModelConfig("gpt-4-turbo", "GPT-4 Turbo", ProviderType.OPENAI, 128000, True, True, True),
        ModelConfig("gpt-4", "GPT-4", ProviderType.OPENAI, 8192, True, False, False),
        ModelConfig("gpt-3.5-turbo", "GPT-3.5 Turbo", ProviderType.OPENAI, 16384, True, False, False),
    ],
    ProviderType.AZURE: [
        ModelConfig("gpt-4o", "Azure GPT-4o", ProviderType.AZURE, 128000, True, True, True),
        ModelConfig("gpt-4", "Azure GPT-4", ProviderType.AZURE, 8192, True, False, False),
        ModelConfig("gpt-35-turbo", "Azure GPT-3.5 Turbo", ProviderType.AZURE, 16384, True, False, False),
    ]
}


def get_all_models() -> List[ModelConfig]:
    """Get all available models from all providers."""
    models = []
    for provider_models in PROVIDER_MODELS.values():
        models.extend(provider_models)
    return models


def get_models_by_provider(provider: ProviderType) -> List[ModelConfig]:
    """Get all models for a specific provider."""
    return PROVIDER_MODELS.get(provider, [])


def get_model_by_id(model_id: str) -> Optional[ModelConfig]:
    """Get model configuration by ID."""
    for models in PROVIDER_MODELS.values():
        for model in models:
            if model.id == model_id:
                return model
    return None


def get_available_providers() -> List[ProviderType]:
    """Get list of providers that have API keys configured."""
    available = []
    
    # Check for OpenAI
    if os.getenv("OPENAI_API_KEY"):
        available.append(ProviderType.OPENAI)
    
    
    
    # Check for Azure
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        available.append(ProviderType.AZURE)
    
    return available


def get_available_models() -> List[ModelConfig]:
    """Get all models from providers that have API keys configured."""
    available_providers = get_available_providers()
    models = []
    
    for provider in available_providers:
        models.extend(get_models_by_provider(provider))
    
    return models


def get_available_models_with_structured_output() -> List[ModelConfig]:
    """Get all models that support structured output from providers that have API keys configured."""
    available_models = get_available_models()
    return [model for model in available_models if model.supports_structured_output]


def get_default_model() -> ModelConfig:
	"""Get the default model based on available providers and environment settings."""
	# First check if a specific model is set in environment
	env_model = os.getenv("AI_MODEL")
	if env_model:
		model = get_model_by_id(env_model)
		if model:
			return model
	
	# Get available models with structured output support and return the first one
	available_models = get_available_models_with_structured_output()
	if available_models:
		return available_models[0]
	
	# Fallback to OpenAI GPT-4o Mini if no API keys are configured
	return ModelConfig("gpt-4o-mini", "GPT-4o Mini", ProviderType.OPENAI, 128000, True, True, True)


def get_provider_display_name(provider: ProviderType) -> str:
    """Get human-readable display name for provider."""
    return {
        ProviderType.OPENAI: "OpenAI",
        ProviderType.AZURE: "Azure OpenAI"
    }.get(provider, provider.value)


def validate_provider_config(provider: ProviderType) -> tuple[bool, str]:
    """Validate that a provider is properly configured."""
    if provider == ProviderType.OPENAI:
        if not os.getenv("OPENAI_API_KEY"):
            return False, "OPENAI_API_KEY is required"
    
    
    
    elif provider == ProviderType.AZURE:
        if not os.getenv("AZURE_OPENAI_API_KEY"):
            return False, "AZURE_OPENAI_API_KEY is required"
        if not os.getenv("AZURE_OPENAI_ENDPOINT"):
            return False, "AZURE_OPENAI_ENDPOINT is required"
    
    return True, "Configuration valid"


def get_model_string_for_agents_sdk(model_config: ModelConfig) -> str:
    """
    Get the model string that should be passed to the OpenAI Agents SDK.
    
    Note: The OpenAI Agents SDK currently only supports OpenAI models directly.
    For other providers, we'll need to use OpenAI-compatible endpoints or
    wait for SDK updates to support multiple providers.
    """
    if model_config.provider == ProviderType.OPENAI:
        return model_config.id
    elif model_config.provider == ProviderType.AZURE:
        # Azure uses deployment names, which should be set in environment
        return model_config.id
    else:
        # For now, fallback to OpenAI model for SDK compatibility
        # This will need to be updated when the SDK supports other providers
        return "gpt-4o-mini"
