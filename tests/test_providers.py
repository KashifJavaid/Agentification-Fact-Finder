import os
import pytest
from unittest.mock import patch

from src.core.providers import (
    ProviderType, ModelConfig, get_all_models, get_models_by_provider,
    get_model_by_id, get_available_providers, get_available_models,
    get_default_model, get_provider_display_name, validate_provider_config,
    get_model_string_for_agents_sdk
)


def test_provider_type_enum():
    """Test that all provider types are defined."""
    assert ProviderType.OPENAI == "openai"
    assert ProviderType.AZURE == "azure"


def test_model_config():
    """Test ModelConfig dataclass."""
    model = ModelConfig("gpt-4o", "GPT-4o", ProviderType.OPENAI, 128000, True, True)
    assert model.id == "gpt-4o"
    assert model.name == "GPT-4o"
    assert model.provider == ProviderType.OPENAI
    assert model.max_tokens == 128000
    assert model.supports_tools is True
    assert model.supports_vision is True
    assert str(model) == "openai:GPT-4o"


def test_get_all_models():
    """Test getting all available models."""
    models = get_all_models()
    assert len(models) > 0
    
    # Check that we have models from different providers
    providers = {model.provider for model in models}
    assert ProviderType.OPENAI in providers
    assert ProviderType.AZURE in providers


def test_get_models_by_provider():
    """Test getting models for specific providers."""
    openai_models = get_models_by_provider(ProviderType.OPENAI)
    assert len(openai_models) > 0
    assert all(model.provider == ProviderType.OPENAI for model in openai_models)
    
    azure_models = get_models_by_provider(ProviderType.AZURE)
    assert len(azure_models) > 0
    assert all(model.provider == ProviderType.AZURE for model in azure_models)


def test_get_model_by_id():
    """Test getting specific models by ID."""
    gpt4o = get_model_by_id("gpt-4o")
    assert gpt4o is not None
    assert gpt4o.id == "gpt-4o"
    assert gpt4o.provider == ProviderType.OPENAI
    
    # Test Azure model
    azure_gpt4o = get_model_by_id("gpt-4o")
    assert azure_gpt4o is not None
    assert azure_gpt4o.id == "gpt-4o"
    
    nonexistent = get_model_by_id("nonexistent-model")
    assert nonexistent is None


def test_get_available_providers_no_keys(monkeypatch):
    """Test getting available providers when no API keys are set."""
    # Clear all API key environment variables
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    
    providers = get_available_providers()
    assert providers == []


def test_get_available_providers_with_openai(monkeypatch):
    """Test getting available providers with OpenAI key."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    
    providers = get_available_providers()
    assert ProviderType.OPENAI in providers
    assert ProviderType.AZURE not in providers


def test_get_available_providers_with_multiple(monkeypatch):
    """Test getting available providers with multiple keys."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "test-endpoint")
    
    providers = get_available_providers()
    assert ProviderType.OPENAI in providers
    assert ProviderType.AZURE in providers


def test_get_available_models(monkeypatch):
    """Test getting available models based on configured providers."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    
    models = get_available_models()
    assert len(models) > 0
    assert all(model.provider == ProviderType.OPENAI for model in models)


def test_get_default_model_with_env(monkeypatch):
    """Test getting default model with environment variable set."""
    monkeypatch.setenv("AI_MODEL", "gpt-4o")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    
    model = get_default_model()
    assert model.id == "gpt-4o"


# Removed legacy test - no longer supporting OPENAI_MODEL


def test_get_default_model_fallback(monkeypatch):
    """Test getting default model fallback."""
    monkeypatch.delenv("AI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    
    model = get_default_model()
    assert model.id == "gpt-4o-mini"  # Fallback model


def test_get_provider_display_name():
    """Test getting provider display names."""
    assert get_provider_display_name(ProviderType.OPENAI) == "OpenAI"
    assert get_provider_display_name(ProviderType.AZURE) == "Azure OpenAI"


def test_validate_provider_config():
    """Test provider configuration validation."""
    # Test OpenAI validation
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
        valid, msg = validate_provider_config(ProviderType.OPENAI)
        assert valid is True
        assert msg == "Configuration valid"
    
    with patch.dict(os.environ, {}, clear=True):
        valid, msg = validate_provider_config(ProviderType.OPENAI)
        assert valid is False
        assert "OPENAI_API_KEY is required" in msg
    
    # Test Azure validation
    with patch.dict(os.environ, {"AZURE_OPENAI_API_KEY": "test-key", "AZURE_OPENAI_ENDPOINT": "test-endpoint"}, clear=False):
        valid, msg = validate_provider_config(ProviderType.AZURE)
        assert valid is True
        assert msg == "Configuration valid"
    
    with patch.dict(os.environ, {}, clear=True):
        valid, msg = validate_provider_config(ProviderType.AZURE)
        assert valid is False
        assert "AZURE_OPENAI_API_KEY is required" in msg


def test_get_model_string_for_agents_sdk():
    """Test getting model string for OpenAI Agents SDK."""
    # OpenAI models should return their ID
    openai_model = ModelConfig("gpt-4o", "GPT-4o", ProviderType.OPENAI, 128000)
    assert get_model_string_for_agents_sdk(openai_model) == "gpt-4o"
    
    # Azure models should return their ID
    azure_model = ModelConfig("gpt-4o", "Azure GPT-4o", ProviderType.AZURE, 128000)
    assert get_model_string_for_agents_sdk(azure_model) == "gpt-4o"
