"""SQLite database schema and query helpers for experiment data."""

import sqlite3
from datetime import datetime, timezone

from gather.config import DB_PATH

_conn: sqlite3.Connection | None = None


def _get_conn() -> sqlite3.Connection:
    """Return (and cache) a module-level SQLite connection."""
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL;")
    return _conn


# ── Schema ────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all four tables if they don't already exist."""
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS games (
            game_id         INTEGER PRIMARY KEY,
            memory_type     TEXT,
            board_seed      INTEGER,
            winner          TEXT,
            total_turns     INTEGER,
            agent_final_vp  INTEGER,
            timed_out       INTEGER DEFAULT 0,
            started_at      TEXT,
            ended_at        TEXT
        );

        CREATE TABLE IF NOT EXISTS turns (
            turn_id             INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id             INTEGER,
            turn_number         INTEGER,
            game_state_json     TEXT,
            memory_context      TEXT,
            legal_actions_json  TEXT,
            action_chosen       TEXT,
            action_reasoning    TEXT,
            raw_llm_output      TEXT,
            parse_failed        INTEGER
        );

        CREATE TABLE IF NOT EXISTS strats (
            strat_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id           INTEGER,
            turn_checkpoint   INTEGER,
            strategy_text     TEXT,
            timestamp         TEXT
        );

        CREATE TABLE IF NOT EXISTS judge_scores (
            score_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id           INTEGER,
            turn_id           INTEGER,
            alignment_score   INTEGER,
            judge_reasoning   TEXT
        );
    """)
    conn.commit()


# ── Game helpers ──────────────────────────────────────────────────────────────

def game_exists(game_id: int) -> bool:
    """Check whether a game row already exists."""
    conn = _get_conn()
    row = conn.execute("SELECT 1 FROM games WHERE game_id = ?", (game_id,)).fetchone()
    return row is not None


def is_game_completed(game_id: int) -> bool:
    """Check whether a game exists AND has an ended_at timestamp."""
    conn = _get_conn()
    row = conn.execute("SELECT 1 FROM games WHERE game_id = ? AND ended_at IS NOT NULL", (game_id,)).fetchone()
    return row is not None


def delete_game_data(game_id: int) -> None:
    """Delete all rows for a given game across games, turns, strats, and judge_scores."""
    conn = _get_conn()
    try:
        conn.execute("DELETE FROM games WHERE game_id = ?", (game_id,))
        conn.execute("DELETE FROM turns WHERE game_id = ?", (game_id,))
        conn.execute("DELETE FROM strats WHERE game_id = ?", (game_id,))
        conn.execute("DELETE FROM judge_scores WHERE game_id = ?", (game_id,))
        conn.commit()
    except Exception as e:
        print(f"[db] delete_game_data error: {e}")


def insert_game(game_id: int, memory_type: str, board_seed: int) -> None:
    """Insert a new game row with started_at timestamp."""
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO games (game_id, memory_type, board_seed, started_at) VALUES (?, ?, ?, ?)",
            (game_id, memory_type, board_seed, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    except Exception as e:
        print(f"[db] insert_game error: {e}")


def update_game(game_id: int, winner: str | None, total_turns: int,
                agent_final_vp: int, ended_at: str, timed_out: int = 0) -> None:
    """Update a game row with final results."""
    conn = _get_conn()
    try:
        conn.execute(
            "UPDATE games SET winner=?, total_turns=?, agent_final_vp=?, ended_at=?, timed_out=? WHERE game_id=?",
            (winner, total_turns, agent_final_vp, ended_at, timed_out, game_id),
        )
        conn.commit()
    except Exception as e:
        print(f"[db] update_game error: {e}")


# ── Turn helpers ──────────────────────────────────────────────────────────────

def insert_turn(game_id: int, turn_number: int, game_state_json: str,
                memory_context: str, legal_actions_json: str,
                action_chosen: str, action_reasoning: str,
                raw_llm_output: str, parse_failed: int) -> int:
    """Insert a turn row and return the new turn_id (cursor.lastrowid)."""
    conn = _get_conn()
    try:
        cur = conn.execute(
            """INSERT INTO turns
               (game_id, turn_number, game_state_json, memory_context,
                legal_actions_json, action_chosen, action_reasoning,
                raw_llm_output, parse_failed)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (game_id, turn_number, game_state_json, memory_context,
             legal_actions_json, action_chosen, action_reasoning,
             raw_llm_output, parse_failed),
        )
        conn.commit()
        return cur.lastrowid  # type: ignore[return-value]
    except Exception as e:
        print(f"[db] insert_turn error: {e}")
        return -1


def get_turns_for_game(game_id: int) -> list[dict]:
    """Return all turn rows for a game, skipping parse_failed=1."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM turns WHERE game_id = ? AND parse_failed = 0 ORDER BY turn_number",
        (game_id,),
    ).fetchall()
    return [dict(r) for r in rows]


# ── Strategy helpers ──────────────────────────────────────────────────────────

def insert_strat(game_id: int, turn_checkpoint: int, strategy_text: str) -> None:
    """Insert a strategy probe row."""
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO strats (game_id, turn_checkpoint, strategy_text, timestamp) VALUES (?, ?, ?, ?)",
            (game_id, turn_checkpoint, strategy_text, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    except Exception as e:
        print(f"[db] insert_strat error: {e}")


def get_initial_strategy(game_id: int) -> str:
    """Return the turn-0 strategy text for a game, or empty string."""
    conn = _get_conn()
    row = conn.execute(
        "SELECT strategy_text FROM strats WHERE game_id = ? AND turn_checkpoint = 0",
        (game_id,),
    ).fetchone()
    return row["strategy_text"] if row else ""


# ── Judge helpers ─────────────────────────────────────────────────────────────

def insert_judge_score(game_id: int, turn_id: int,
                       alignment_score: int, judge_reasoning: str) -> None:
    """Insert a judge score row."""
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO judge_scores (game_id, turn_id, alignment_score, judge_reasoning) VALUES (?, ?, ?, ?)",
            (game_id, turn_id, alignment_score, judge_reasoning),
        )
        conn.commit()
    except Exception as e:
        print(f"[db] insert_judge_score error: {e}")


# ── Aggregate queries ────────────────────────────────────────────────────────

def get_all_completed_game_ids() -> list[int]:
    """Return game_ids from games where ended_at IS NOT NULL."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT game_id FROM games WHERE ended_at IS NOT NULL ORDER BY game_id"
    ).fetchall()
    return [r["game_id"] for r in rows]


def get_unjudged_game_ids() -> list[int]:
    """Return game_ids that have turns but zero rows in judge_scores."""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT DISTINCT t.game_id
        FROM turns t
        LEFT JOIN judge_scores js ON t.game_id = js.game_id
        WHERE js.score_id IS NULL
          AND t.parse_failed = 0
        ORDER BY t.game_id
    """).fetchall()
    return [r["game_id"] for r in rows]
