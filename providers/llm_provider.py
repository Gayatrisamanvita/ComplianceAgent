"""
LLM Provider abstraction layer.
Supports NVIDIA, Databricks, Groq, and OpenAI providers.
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any
from enum import Enum
import logging
import os

logger = logging.getLogger(__name__)


class LLMProviderType(Enum):
    """Supported LLM providers."""
    NVIDIA = "nvidia"
    DATABRICKS = "databricks"
    GROQ = "groq"
    OPENAI = "openai"


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, model: str, temperature: float = 0.1, max_tokens: int = 4096):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    @abstractmethod
    def invoke(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Invoke the LLM with a prompt and optional system message."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is properly configured and available."""
        pass


class NVIDIAProvider(BaseLLMProvider):
    """NVIDIA NIM LLM provider."""
    
    def __init__(
        self,
        model: str = "meta/llama-3.1-405b-instruct",
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        top_p: float = 0.7
    ):
        super().__init__(model, temperature, max_tokens)
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
        self.top_p = top_p
        self._client = None
        
        if self.api_key:
            try:
                from langchain_nvidia_ai_endpoints import ChatNVIDIA
                self._client = ChatNVIDIA(
                    model=model,
                    api_key=self.api_key,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens
                )
            except ImportError:
                logger.warning("langchain_nvidia_ai_endpoints not installed")
            except Exception as e:
                logger.warning(f"Failed to initialize NVIDIA provider: {e}")
    
    def invoke(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self._client:
            raise ValueError("NVIDIA provider not initialized")
        
        from langchain_core.messages import HumanMessage, SystemMessage
        
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        response = self._client.invoke(messages)
        return response.content
    
    def is_available(self) -> bool:
        return self._client is not None


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider."""
    
    def __init__(
        self,
        model: str = "llama-3.1-70b-versatile",
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096
    ):
        super().__init__(model, temperature, max_tokens)
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self._client = None
        
        if self.api_key:
            try:
                from groq import Groq
                self._client = Groq(api_key=self.api_key)
            except ImportError:
                logger.warning("groq package not installed")
            except Exception as e:
                logger.warning(f"Failed to initialize Groq provider: {e}")
    
    def invoke(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self._client:
            raise ValueError("Groq provider not initialized")
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.choices[0].message.content
    
    def is_available(self) -> bool:
        return self._client is not None


class DatabricksProvider(BaseLLMProvider):
    """Databricks Foundation Model provider."""
    
    def __init__(
        self,
        model: str = "databricks-dbrx-instruct",
        endpoint: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096
    ):
        super().__init__(model, temperature, max_tokens)
        self.host = os.getenv("DATABRICKS_HOST")
        self.token = os.getenv("DATABRICKS_TOKEN")
        self.endpoint = endpoint or os.getenv("DATABRICKS_ENDPOINT", model)
        self._client = None
        
        if self.host and self.token:
            try:
                from langchain_databricks import ChatDatabricks
                self._client = ChatDatabricks(
                    endpoint=self.endpoint,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
            except ImportError:
                logger.warning("langchain_databricks not installed")
            except Exception as e:
                logger.warning(f"Failed to initialize Databricks provider: {e}")
    
    def invoke(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self._client:
            raise ValueError("Databricks provider not initialized")
        
        from langchain_core.messages import HumanMessage, SystemMessage
        
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        response = self._client.invoke(messages)
        return response.content
    
    def is_available(self) -> bool:
        return self._client is not None


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM provider."""
    
    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096
    ):
        super().__init__(model, temperature, max_tokens)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._client = None
        
        if self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                logger.warning("openai package not installed")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI provider: {e}")
    
    def invoke(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self._client:
            raise ValueError("OpenAI provider not initialized")
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.choices[0].message.content
    
    def is_available(self) -> bool:
        return self._client is not None


# Provider registry
_PROVIDERS = {
    LLMProviderType.NVIDIA: NVIDIAProvider,
    LLMProviderType.DATABRICKS: DatabricksProvider,
    LLMProviderType.GROQ: GroqProvider,
    LLMProviderType.OPENAI: OpenAIProvider,
}


def get_llm_provider(
    provider_type: Optional[str] = None,
    **kwargs
) -> BaseLLMProvider:
    """
    Factory function to get an LLM provider.
    
    Args:
        provider_type: One of 'nvidia', 'databricks', 'groq', 'openai'.
                      If None, defaults to LLM_PROVIDER env var or 'nvidia'.
        **kwargs: Provider-specific configuration.
    
    Returns:
        An initialized LLM provider instance.
    """
    provider_str = provider_type or os.getenv("LLM_PROVIDER", "nvidia")
    
    try:
        provider_enum = LLMProviderType(provider_str.lower())
    except ValueError:
        logger.warning(f"Unknown provider '{provider_str}', falling back to NVIDIA")
        provider_enum = LLMProviderType.NVIDIA
    
    provider_class = _PROVIDERS[provider_enum]
    provider = provider_class(**kwargs)
    
    if not provider.is_available():
        logger.warning(f"{provider_enum.value} provider not available, trying fallbacks...")
        # Try fallback providers
        for fallback_type in [LLMProviderType.NVIDIA, LLMProviderType.GROQ, LLMProviderType.OPENAI]:
            if fallback_type != provider_enum:
                fallback = _PROVIDERS[fallback_type](**kwargs)
                if fallback.is_available():
                    logger.info(f"Using {fallback_type.value} as fallback provider")
                    return fallback
        raise ValueError("No LLM provider available. Please configure API keys.")
    
    return provider
