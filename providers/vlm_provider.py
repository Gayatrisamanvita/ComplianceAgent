"""
VLM (Vision Language Model) Provider abstraction layer.
Supports Google Gemini Vision and future providers.
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any, Union
from enum import Enum
import logging
import os
import base64

logger = logging.getLogger(__name__)


class VLMProviderType(Enum):
    """Supported VLM providers."""
    GEMINI = "gemini"
    OPENAI = "openai"


class BaseVLMProvider(ABC):
    """Abstract base class for VLM providers."""
    
    def __init__(self, model: str):
        self.model = model
    
    @abstractmethod
    def analyze_image(
        self,
        image: Union[bytes, str],
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """Analyze an image with the given prompt."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is properly configured."""
        pass


class GeminiVLMProvider(BaseVLMProvider):
    """Google Gemini Vision provider."""
    
    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None
    ):
        super().__init__(model)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self._client = None
        
        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel(model)
            except ImportError:
                logger.warning("google-generativeai not installed")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
    
    def analyze_image(
        self,
        image: Union[bytes, str],
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        if not self._client:
            raise ValueError("Gemini provider not initialized")
        
        import google.generativeai as genai
        from PIL import Image
        import io
        
        # Convert image to PIL Image
        if isinstance(image, bytes):
            pil_image = Image.open(io.BytesIO(image))
        elif isinstance(image, str) and os.path.isfile(image):
            pil_image = Image.open(image)
        else:
            raise ValueError("Image must be bytes or file path")
        
        # Build prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        response = self._client.generate_content([full_prompt, pil_image])
        return response.text
    
    def is_available(self) -> bool:
        return self._client is not None


class OpenAIVLMProvider(BaseVLMProvider):
    """OpenAI GPT-4 Vision provider."""
    
    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None
    ):
        super().__init__(model)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._client = None
        
        if self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                logger.warning("openai not installed")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI: {e}")
    
    def analyze_image(
        self,
        image: Union[bytes, str],
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        if not self._client:
            raise ValueError("OpenAI provider not initialized")
        
        # Convert image to base64
        if isinstance(image, bytes):
            image_b64 = base64.b64encode(image).decode("utf-8")
        elif isinstance(image, str) and os.path.isfile(image):
            with open(image, "rb") as f:
                image_b64 = base64.b64encode(f.read()).decode("utf-8")
        else:
            raise ValueError("Image must be bytes or file path")
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                }
            ]
        })
        
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=4096
        )
        return response.choices[0].message.content
    
    def is_available(self) -> bool:
        return self._client is not None


# Provider registry
_PROVIDERS = {
    VLMProviderType.GEMINI: GeminiVLMProvider,
    VLMProviderType.OPENAI: OpenAIVLMProvider,
}


def get_vlm_provider(
    provider_type: Optional[str] = None,
    **kwargs
) -> BaseVLMProvider:
    """
    Factory function to get a VLM provider.
    
    Args:
        provider_type: One of 'gemini', 'openai'.
                      Defaults to VLM_PROVIDER env var or 'gemini'.
        **kwargs: Provider-specific configuration.
    
    Returns:
        An initialized VLM provider instance.
    """
    provider_str = provider_type or os.getenv("VLM_PROVIDER", "gemini")
    
    try:
        provider_enum = VLMProviderType(provider_str.lower())
    except ValueError:
        logger.warning(f"Unknown VLM provider '{provider_str}', falling back to Gemini")
        provider_enum = VLMProviderType.GEMINI
    
    provider_class = _PROVIDERS[provider_enum]
    provider = provider_class(**kwargs)
    
    if not provider.is_available():
        logger.warning(f"{provider_enum.value} VLM not available, trying fallbacks...")
        for fallback_type in [VLMProviderType.GEMINI, VLMProviderType.OPENAI]:
            if fallback_type != provider_enum:
                fallback = _PROVIDERS[fallback_type](**kwargs)
                if fallback.is_available():
                    logger.info(f"Using {fallback_type.value} as fallback VLM provider")
                    return fallback
        raise ValueError("No VLM provider available. Please configure API keys.")
    
    return provider
