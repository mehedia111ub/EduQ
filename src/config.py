import os
from pathlib import Path
from dotenv import load_dotenv

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

# Load local environment variables
load_dotenv(PROJECT_ROOT / ".env")

# OpenAI configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small"
)

CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL",
    "gpt-4o-mini"
)

# Trained subject classification model
CLASSIFIER_PATH = (
    MODEL_DIR / "eduq_subject_classifier.joblib"
)

# Document processing configuration
SUPPORTED_FILE_TYPES = ["pdf"]

# Planned document formats for future implementation
FUTURE_FILE_TYPES = [
    "docx",
    "txt",
    "csv",
    "html",
    "xlsx",
    "pptx",
    "md",
]

MAX_FILE_SIZE_MB = 10
MAX_DOCUMENTS = 5
MAX_TOTAL_WORDS = 30000

# RAG configuration
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 5

# Question generation configuration
DIFFICULTY_LEVELS = [
    "Easy",
    "Moderate",
    "Hard",
    "Extra Hard",
    "Creative"
]

MIN_QUESTIONS = 1
MAX_QUESTIONS = 10