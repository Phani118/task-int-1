"""Conversation memory manager with automatic rolling summarization."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class ConversationMemory:
    max_recent_turns: int = 6
    summary: str = ""
    turns: list[Turn] = field(default_factory=list)
    summarization_count: int = 0

    def add_turn(self, role: str, content: str) -> bool:
        """Append a sanitized turn and summarize older turns when exceeding max_recent_turns."""
        self.turns.append(Turn(role=role, content=content))
        if len(self.turns) > self.max_recent_turns:
            self._compress_oldest()
            return True
        return False

    def _compress_oldest(self) -> None:
        overflow = len(self.turns) - self.max_recent_turns
        old_turns = self.turns[:overflow]
        self.turns = self.turns[overflow:]
        snippets = []
        for t in old_turns:
            prefix = "User" if t.role == "user" else "Assistant"
            short = t.content.strip().replace("\n", " ")
            if len(short) > 100:
                short = short[:97] + "..."
            snippets.append(f"{prefix}: {short}")
        addition = " | ".join(snippets)
        if self.summary:
            self.summary = f"{self.summary} || {addition}"
        else:
            self.summary = addition
        if len(self.summary) > 800:
            self.summary = "..." + self.summary[-797:]
        self.summarization_count += 1

    def build_context(self) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if self.summary:
            msgs.append({"role": "system", "content": f"Summary of earlier conversation: {self.summary}"})
        for t in self.turns:
            msgs.append({"role": t.role, "content": t.content})
        return msgs

    def clear(self) -> None:
        self.summary = ""
        self.turns.clear()
        self.summarization_count = 0
