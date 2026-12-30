"""Deterministic randomness.

Python salts ``hash(str)`` per process, so it must never seed anything. Every
random stream is derived from the simulation seed plus a name instead. Separate
named streams also keep paired ablations honest: switching one component off
does not change the numbers another component draws.
"""

from __future__ import annotations

import hashlib
import random


def stable_seed(*parts: object) -> int:
    """Return a 31-bit seed that is identical in every process."""
    text = "\x1f".join(str(part) for part in parts)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 2**31


class RngStreams:
    """Named ``random.Random`` streams derived from one seed."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._streams: dict[str, random.Random] = {}

    def get(self, name: str) -> random.Random:
        if name not in self._streams:
            self._streams[name] = random.Random(stable_seed(self.seed, name))
        return self._streams[name]

    def seed_for(self, *parts: object) -> int:
        return stable_seed(self.seed, *parts)
