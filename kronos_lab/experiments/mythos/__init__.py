"""Mythos: strange facts told as ordinary stories that the shared memory pulls back to itself."""

from __future__ import annotations

import math

from kronos_lab.core import Claim, Experiment

from .arms import ARMS, run

RECOVERED = "exceptions_h12_k6"  # rule-breaking effects recovered, 12 retellings, 6 lineages

CLAIMS = (
    # The inventor's five conditions for abandoning the idea, with his thresholds.
    # ``log_life`` is measured where food is scarce; ``log_life_plenty`` is reported only.
    Claim("own dreams beat random strings in the same memory", RECOVERED, "mythos", "random_code", 0.15),
    Claim("one memory beats the best equal split", RECOVERED, "mythos", "split_memory", 0.15),
    Claim("the dreams must be one's own", RECOVERED, "mythos", "alien_book", 0.10),
    Claim("lives are 15% longer than with literal gossip", "log_life", "mythos", "literal", math.log(1.15)),
    Claim("lives are longer than with the plain controller", "log_life", "mythos", "plain", 0.0),
    Claim("translation loses at most 10% of the canon per generation", "canon_loss", "mythos", None,
          0.10, higher_is_better=False),
    # Two more, required by the lab's rules: ablate the load-bearing part, and face the
    # strongest simple control with the same information.
    Claim("dreaming beats picking scenes people saw", RECOVERED, "mythos", "lived_book", 0.0),
    Claim("reading a tale beats fearing whatever has a tale", "log_life", "mythos", "taboo", 0.0),
)

EXPERIMENT = Experiment(
    key="mythos",
    title="Mythos: knowledge stored in the fixed points of the village's own forgetting",
    question="Can the bias that destroys rare knowledge protect it?",
    arms=tuple(ARMS),
    claims=CLAIMS,
    run=run,
)
