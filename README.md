# Genesys World: Proto-AGI Cognitive Sandbox

![Version](https://img.shields.io/badge/version-8.1_ML--Enabled-blueviolet)
![Tests](https://img.shields.io/badge/tests-47_Passed-brightgreen)
![Python](https://img.shields.io/badge/python-3.11+-blue)

**Genesys World** is a multi-agent research simulation exploring autonomous intelligence emergence through pure algorithmic engineering - no LLMs, just cognitive architectures.

---

## 🧠 The 8 Levels of Intelligence

### Level 1-2: Reactive & Learning
- **Utility Engine**: Agents respond to needs (hunger, fatigue, social, curiosity)
- **Rule Induction**: Experience-based "If-Then" rule learning
- **Belief Revision**: Bayesian source tracking and verification

### Level 3-4: Strategic & Meta-Cognitive  
- **HTN Planning**: Multi-step goal execution with 2-3 hop chains
- **Theory of Mind**: Mental models of others' reliability
- **Strategy Pivot**: Dynamic strategy switching based on performance

### Level 5-6: Proto-AGI & Emotional
- **Conscious Reproduction**: Agents *decide* to reproduce based on resources & bonds
- **Limbic Engine**: Complex emotions (grief, joy, despair, anger)
- **Ego Identity**: Self-image maintenance with cognitive dissonance

### Level 7: Cultural Knowledge
- **Manuscripts**: Agents write insights to artifacts
- **Knowledge Transfer**: Reading enables learning without direct experience

### Level 8: Proto-AGI Breakthrough (Current)
- **Compositional Tokens**: Semantic token generation (`tok-field-is-safe`)
- **Meta-Learning**: **ML-powered inverse learning** (SGDClassifier from sklearn)
- **Curiosity-Driven Hypothesis Testing**: Active hypothesis formation and testing
- **Multi-Hop Reasoning**: Explicit depth tracking in goal chains

---

## 🏗️ Architecture

```
village_sim/
├── agents/          # AgentState, factory, reputation
├── cognition/      # HTN Planner, utility, belief revision, meta-learning, curiosity
├── simulation/     # Engine, pipeline, action handlers
├── world/          # World state, locations, grid
└── memory/         # SQLite persistence
```

### Key Components

| Component | Purpose |
|-----------|---------|
| `HTNPlanner` | Hierarchical task decomposition |
| `UtilityDecisionEngine` | Multi-need utility scoring |
| `BeliefRevisionEngine` | Bayesian belief updates with source tracking |
| `MetaLearningEngine` | Inverse learning from outcomes |
| `CuriosityEngine` | Hypothesis formation and testing |

---

## 🚀 Quick Start

```bash
# Install
pip install -e .

# Run tests
python -m pytest tests/ -v

# Run simulation (1000 ticks)
python -c "
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

config = SimulationConfig()
engine = SimulationEngine(config, reset=True)
for i in range(1000):
    engine.step()
print(f'Alive: {len([a for a in engine.agents if a.is_alive])}')
engine.close()
"

# CLI Dashboard (recommended)
python cli.py

# Web UI
python web_server.py
```

---

## 📊 Simulation Characteristics

- **Population**: Naturally stabilizes at ~10-25 agents
- **Tick Duration**: ~40ms/tick at 15 agents, scales with population
- **Lifespan**: 800-1500 ticks per agent (genetic variance)
- **Reproduction**: Requires food, health, social bonds, population < 15

---

## 🧪 Testing

```
48 tests covering:
├── HTN planning & interrupts
├── Utility curves (hunger, fatigue, fear)
├── Economic transactions
├── Language token generation
├── Meta-learning (ML-powered inverse adjustment)
└── Strategy pivots
```

## 🤖 Machine Learning (v8.1)

Real ML in `meta_learning.py` using **scikit-learn SGDClassifier**:
- Online learning via `partial_fit()`
- Feature extraction: action_type + needs + weights → 10-dim vector
- ML-driven weight adjustment prediction
- Fallback heuristics when not yet trained
- Zero external API calls

## 📟 CLI Dashboard

Run live simulation dashboard:
```bash
python cli.py
```
- Displays population, resources, agents in real-time
- Updates every 5 ticks
- Press **Ctrl+C** to stop

## 🚦 Controls

---

## 🔄 Current Known Issues

1. **Population Oscillation** - Wild swings (7↔24) due to threshold-based reproduction
2. **Death Spiral** - When population < 3, survivors are too old/unbonded to recover

*See handoff.md for detailed technical debt*

---

## 📜 License

MIT

*Genesys World: Where code learns to live, lie, and lead.*