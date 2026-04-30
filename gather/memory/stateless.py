"""Stateless memory – always returns empty context (control condition)."""


class StatelessMemory:
    """No-op memory backend. Acts as the baseline control condition."""

    def __init__(self) -> None:
        pass

    def record(self, turn_number: int, game_state_summary: str,
               action: str, reasoning: str) -> None:
        """No-op: stateless memory does not record anything."""
        pass

    def retrieve(self, current_summary: str) -> str:
        """Always returns an empty string."""
        return ""

    def reset(self) -> None:
        """No-op: nothing to clear."""
        pass
