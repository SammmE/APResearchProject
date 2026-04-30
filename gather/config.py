"""Configuration constants and environment variable loading."""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

# ── Model Settings ────────────────────────────────────────────────────────────
AGENT_MODEL: str = "openai/gpt-oss-120b"
JUDGE_MODEL: str = "gpt-4.1"
TEMPERATURE: float = 0.15

# ── Experiment Parameters ─────────────────────────────────────────────────────
TOTAL_GAMES: int = 90
GAMES_PER_CONDITION: int = 30
STRATEGY_PROBE_INTERVAL: int = 10
MAX_TURNS: int = 150

# ── RAG Settings ──────────────────────────────────────────────────────────────
RAG_TOP_K: int = 4
EMBED_MODEL: str = "all-MiniLM-L6-v2"

# ── Paths ─────────────────────────────────────────────────────────────────────
DB_PATH: str = "./data.db"
BATCH_JSONL_PATH: str = "./judge_batch.jsonl"
BATCH_RESULTS_PATH: str = "./judge_batch_results.jsonl"

# ── Memory Condition Mapping ──────────────────────────────────────────────────
MEMORY_TYPES: list[str] = ["stateless", "recurrent", "rag"]


def memory_type_for_game(game_id: int) -> str:
    """Return the deterministic memory type for a given game_id (1-indexed)."""
    if game_id <= GAMES_PER_CONDITION:
        return "stateless"
    elif game_id <= 2 * GAMES_PER_CONDITION:
        return "recurrent"
    else:
        return "rag"
