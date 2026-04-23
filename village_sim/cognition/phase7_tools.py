from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class KnowledgeBase:
    def __init__(self):
        self.entries = []
        self.vocab = {}
        self.next_id = 1
        self.embed = nn.Embedding(512, 16)

    def add(self, topic, text):
        self.entries.append({"topic": topic, "text": text})

    def query(self, q, top_k=3):
        qw = set(q.lower().split())
        scores = []
        for e in self.entries:
            ew = set(e["text"].lower().split())
            overlap = len(qw & ew)
            scores.append(overlap / max(1, len(qw | ew)))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [{**self.entries[i], "score": s} for i, s in ranked[:top_k] if s > 0]


class ToolExecutor:
    def __init__(self, kb):
        self.kb = kb

    def execute(self, agent, tool, params):
        if tool == "query_kb":
            return self.kb.query(params.get("q", ""))
        if tool == "inspect_inventory":
            return dict(agent.inventory)
        if tool == "check_location":
            return "unknown"
        return {"error": "unknown_tool"}


class ProgramGenerator:
    def generate(self, agent):
        if agent.hunger > 0.6:
            return [{"tool": "query_kb", "params": {"q": "food"}}]
        if agent.curiosity > 0.6:
            return [{"tool": "query_kb", "params": {"q": "discovery"}}]
        return [{"tool": "inspect_inventory", "params": {}}]
