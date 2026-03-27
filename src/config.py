"""Configuration and settings."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
TANIGUCHI_DIR = PROJECT_ROOT / "Taniguchi"
HIRAI_DIR = PROJECT_ROOT / "Hirai"
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
PROFILES_DIR = KNOWLEDGE_DIR / "profiles"
CHROMA_DIR = KNOWLEDGE_DIR / "chroma_db"

# API (only needed for build_profiles.py / build_index.py)
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-6"  # used only by build scripts

# Dialogue structure
NUM_EXCHANGE_ROUNDS = 3         # Number of back-and-forth rounds
MAX_TOKENS_TURN = 500           # Per turn (short, focused)
MAX_TOKENS_OPENING = 600        # First turn (slightly longer)
MAX_TOKENS_SYNTHESIS = 1500     # Structural summary
MAX_TOKENS_ORCHESTRATOR = 800   # Orchestrator (hidden) analysis

# Knowledge
CHUNK_SIZE = 800         # tokens (approximate)
RETRIEVAL_TOP_K = 6      # passages per researcher per phase
