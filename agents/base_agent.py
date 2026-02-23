"""
Base Agent class with provider-agnostic LLM integration.
Supports NVIDIA, Databricks, Groq, and OpenAI through the providers abstraction.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import logging
import os

# Import provider abstraction
import sys
sys.path.append('..')

try:
    from providers import get_llm_provider, BaseLLMProvider
except ImportError:
    # Fallback to local import
    from providers.llm_provider import get_llm_provider, BaseLLMProvider

from config import NVIDIA_API_KEY, MODEL_NAME, LLM_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Base class for all agents in the compliance audit system."""
    
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        api_key: str = NVIDIA_API_KEY,
        temperature: float = LLM_CONFIG["temperature"],
        top_p: float = LLM_CONFIG["top_p"],
        max_tokens: int = LLM_CONFIG["max_tokens"],
        provider_type: Optional[str] = None
    ):
        """
        Initialize the base agent with LLM provider.
        
        Args:
            model_name: Model to use for LLM calls
            api_key: API key (for backward compatibility)
            temperature: LLM temperature
            top_p: Top-p sampling parameter
            max_tokens: Maximum tokens in response
            provider_type: LLM provider ('nvidia', 'databricks', 'groq', 'openai')
        """
        self.model_name = model_name
        self.api_key = api_key
        
        # Initialize LLM provider
        self.llm_provider: Optional[BaseLLMProvider] = None
        self.llm = None  # Keep for backward compatibility
        
        # Determine provider type
        provider = provider_type or os.getenv("LLM_PROVIDER", "nvidia")
        
        try:
            self.llm_provider = get_llm_provider(
                provider_type=provider,
                model=model_name,
                api_key=api_key if provider == "nvidia" else None,
                temperature=temperature,
                max_tokens=max_tokens
            )
            # Set llm for backward compatibility
            if hasattr(self.llm_provider, '_client'):
                self.llm = self.llm_provider._client
        except Exception as e:
            logger.warning(f"Failed to initialize LLM provider: {e}")
            self.llm_provider = None
        
        self.name = self.__class__.__name__
        provider_name = provider if self.llm_provider else "none"
        logger.info(f"Initialized {self.name} with {provider_name} provider")
    
    def invoke_llm(
        self,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """Invoke the LLM with a prompt and optional system message."""
        if not self.llm_provider:
            raise ValueError("LLM provider not initialized. Please configure API keys.")
        
        try:
            return self.llm_provider.invoke(prompt, system_prompt)
        except Exception as e:
            logger.error(f"Error invoking LLM: {e}")
            raise
    
    @abstractmethod
    def process(self, data: Any) -> Dict[str, Any]:
        """Process input data. Must be implemented by subclasses."""
        pass
    
    def log(self, message: str, level: str = "info"):
        """Log a message with the agent's name."""
        log_func = getattr(logger, level, logger.info)
        log_func(f"[{self.name}] {message}")
