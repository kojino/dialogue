"""Blackboard: shared dialogue state between researcher agents."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Entry:
    round_num: int
    author: str        # "taniguchi" | "hirai" | "orchestrator"
    content: str
    timestamp: float = field(default_factory=time.time)


DISPLAY_NAMES = {
    "taniguchi": "谷口忠大 (Taniguchi)",
    "hirai": "平井靖史 (Hirai)",
}


class Blackboard:
    """Structured shared knowledge space for the dialogue."""

    def __init__(self):
        self.entries: list[Entry] = []
        self.language: str = "ja"
        self.question: str = ""

    def add(self, round_num: int, author: str, content: str) -> Entry:
        entry = Entry(round_num=round_num, author=author, content=content)
        self.entries.append(entry)
        return entry

    def get_researcher_entries(self) -> list[Entry]:
        """Get only researcher entries (not orchestrator)."""
        return [e for e in self.entries if e.author != "orchestrator"]

    def get_dialogue_history(self) -> str:
        """Format the conversation so far as a readable dialogue."""
        parts = []
        for e in self.get_researcher_entries():
            name = DISPLAY_NAMES.get(e.author, e.author)
            parts.append(f"**{name}**:\n{e.content}")
        return "\n\n".join(parts)

    def get_dialogue_for_researcher(self, researcher: str) -> str:
        """Get dialogue context for a researcher — question + all prior turns."""
        parts = [f"## 質問\n{self.question}"]
        for e in self.get_researcher_entries():
            name = DISPLAY_NAMES.get(e.author, e.author)
            parts.append(f"**{name}**:\n{e.content}")
        return "\n\n".join(parts)

    def format_full_dialogue(self) -> str:
        """Format the complete dialogue for final output / summary input."""
        sections = []
        for e in self.entries:
            if e.author == "orchestrator":
                continue
            name = DISPLAY_NAMES.get(e.author, e.author)
            sections.append(f"### {name}\n{e.content}")
        return f"## 質問\n{self.question}\n\n" + "\n\n---\n\n".join(sections)
