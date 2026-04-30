"""Recurrent memory – appends a growing turn-by-turn history."""


class RecurrentMemory:
    """Maintains a growing text log of all past turns, trimmed at 60 000 chars."""

    MAX_CHARS: int = 60_000

    def __init__(self) -> None:
        self.history: list[str] = []

    def record(self, turn_number: int, game_state_summary: str,
               action: str, reasoning: str) -> None:
        """Append a formatted entry to the history list."""
        entry = f"Turn {turn_number}: [{game_state_summary}] → Action: {action}. Reason: {reasoning}"
        self.history.append(entry)

    def retrieve(self, current_summary: str) -> str:
        """Return all history entries joined by newlines, trimming oldest if too long."""
        text = "\n".join(self.history)
        while len(text) > self.MAX_CHARS and len(self.history) > 1:
            self.history.pop(0)
            text = "\n".join(self.history)
        return text

    def reset(self) -> None:
        """Clear the history."""
        self.history.clear()
