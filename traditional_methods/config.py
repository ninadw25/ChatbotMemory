"""
ChatbotMemory config: LLM provider selection (Gemini or Ollama)
"""
import os
from dotenv import load_dotenv
load_dotenv()

# Supported providers: "gemini" or "ollama"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")  # default to gemini

# Gemini config
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.7"))

# Ollama config
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")

# Langfuse config (optional)
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")


def get_llm():
    """
    Returns the selected LLM instance based on LLM_PROVIDER.
    """
    if LLM_PROVIDER.lower() == "ollama":
        from langchain_ollama.llms import OllamaLLM
        return OllamaLLM(model=OLLAMA_MODEL)
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=GEMINI_TEMPERATURE
        )


def get_langfuse_handler():
    """
    Returns a Langfuse CallbackHandler if keys are set, else None.
    """
    try:
        if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
            from langfuse.langchain import CallbackHandler
            return CallbackHandler(
                public_key=LANGFUSE_PUBLIC_KEY,
                secret_key=LANGFUSE_SECRET_KEY,
                host=LANGFUSE_HOST
            )
    except Exception as e:
        print(f"Langfuse handler error: {e}")
    return None
