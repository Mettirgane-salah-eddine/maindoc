"""Journal des appels d'outils, partagé par les outils locaux et MCP."""

from __future__ import annotations

import re
from dataclasses import dataclass

@dataclass
class ToolCall:
    name: str
    argument: str
    result_length: int
    pages: list[int]


_calls: list[ToolCall] = []


def record(name: str, argument: str, result: str) -> None:
    pages = [int(page) for page in re.findall(r"\[page (\d+)", result)]
    _calls.append(ToolCall(name, argument, len(result), sorted(set(pages))))


def calls() -> list[ToolCall]:
    return list(_calls)


def reset() -> None:
    _calls.clear()
