# Genesys World - Handoff Document

## Current Status (2026-04-13)

### Working Features
- 26 tests passing
- Population stabilization (oscillates between 7-25 naturally)
- Multi-hop HTN planning (2-3 hop chains)
- Level 8 modules integrated (MetaLearning, Curiosity)
- Natural reproduction system with population awareness

### Pending Tasks

#### Critical Issues

1. **Population Oscillation Problem**
   - Population swings wildly (7→24→7→13→22 in 5000 ticks)
   - Root cause: "desperate reproduction" mode triggers too easily
   - Fix needed: Smooth population pressure curve instead of threshold-based

2. **Agent Aging Death Spiral**
   - When population dips below ~5, the 2-3 survivors are too old to reproduce effectively
   - They have no attachment to each other (never socialized together)
   - Fix needed: Either extend reproductive window or ensure social bonds form in crisis

#### Secondary Issues

3. **Performance at Scale**
   - 5000 ticks: ~7 minutes (400ms/tick avg)
   - 2000 ticks: ~80 seconds
   - Each agent does O(n) processing per tick
   - Population capped by performance (~30-50 stable)

4. **Code Quality**
   - Some debug `print` statements in belief_revision.py (now removed)
   - Pipeline.py has inline code for Level 8 that could be refactored to separate phase

### Files Modified Recently

```
village_sim/cognition/planner.py      - Fixed goal stack structure, reproduction logic
village_sim/cognition/curiosity.py    - Fixed uncertainty calculation
village_sim/cognition/meta_learning.py - Fixed type hint, added fallback
village_sim/simulation/pipeline.py    - Integrated Level 8 engines
village_sim/simulation/engine.py    - Added MetaLearning, Curiosity engines
village_sim/agents/models.py          - Added planning_depth/chain serialization
village_sim/cognition/belief_revision.py - Removed debug prints
tests/test_htn.py                     - Updated to match sibling-based goal structure
```

### Next Steps Recommendation

1. **Fix reproduction physics** - Use a logistic growth curve for population
2. **Add population floor** - If alive < 3, emergency reproduction with no conditions
3. **Reduce max_age variance** - Make max_age inheritance more conservative
4. **Add attachment propagation** - Children inherit some attachment to parents' friends

---

*Proto-AGI Level: ~45% toward full AGI*