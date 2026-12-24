"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
ATLAS_CREDENTIALS_FILE = PROJECT_ROOT / "atlas-credentials.env"

# Load local credential files if present without overriding already-set shell variables.
# Never log or print values from these files.
load_dotenv(dotenv_path=ENV_FILE, override=False)
load_dotenv(dotenv_path=ATLAS_CREDENTIALS_FILE, override=False)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_MONGODB_DB = "exam_evaluator"
EVALUATOR_PROMPT_VERSION = "eval-v1"

_PLACEHOLDER_KEYS = {
    "your_gemini_api_key_here",
    "your_api_key_here",
}
_PLACEHOLDER_MODELS = {
    "your_selected_gemini_model",
}
_PLACEHOLDER_MONGO_URIS = {
    "your_mongodb_uri_here",
    "mongodb://localhost:27017",
}


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key without exposing it in errors or logs.

    Checks GEMINI_API_KEY first, then falls back to GOOGLE_API_KEY for
    compatibility with langchain-google-genai.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    cleaned = api_key.strip()

    if not cleaned or cleaned in _PLACEHOLDER_KEYS:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and set "
            "a valid GEMINI_API_KEY (or export it in your environment)."
        )

    return cleaned


def get_gemini_model() -> str:
    """Return the configured Gemini model name or the default current model."""
    configured = (os.getenv("GEMINI_MODEL") or "").strip()

    if not configured or configured in _PLACEHOLDER_MODELS:
        return DEFAULT_GEMINI_MODEL

    return configured


def get_mongodb_uri() -> str:
    """Return the MongoDB connection URI without exposing it in errors or logs."""
    uri = (os.getenv("MONGODB_URI") or "").strip()
    if not uri or uri in _PLACEHOLDER_MONGO_URIS:
        raise ValueError(
            "MONGODB_URI is not configured. Set it in .env or atlas-credentials.env."
        )
    return uri


def get_mongodb_database_name() -> str:
    """Return the MongoDB database name used for exams, students, and evaluations."""
    configured = (os.getenv("MONGODB_DATABASE") or "").strip()
    return configured or DEFAULT_MONGODB_DB


def get_evaluator_prompt_version() -> str:
    """Return the evaluator prompt version stored with each evaluation."""
    configured = (os.getenv("EVALUATOR_PROMPT_VERSION") or "").strip()
    return configured or EVALUATOR_PROMPT_VERSION
