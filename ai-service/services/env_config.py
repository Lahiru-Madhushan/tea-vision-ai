import os
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent.parent


def load_app_env() -> None:
    """Load env files; chatBot/.env overrides ai-service/.env."""
    load_dotenv(APP_DIR / ".env")
    load_dotenv(APP_DIR / "chatBot" / ".env", override=True)


def get_openai_api_key() -> str | None:
    return os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")


def get_gemini_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def get_llm_api_key() -> str | None:
    """Key for whichever LLM provider the chatbot will use (Gemini preferred)."""
    return get_gemini_api_key() or get_openai_api_key()
