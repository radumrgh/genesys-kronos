import os, re
from pathlib import Path

# Fix goal_builder.py
GB = Path('village_sim/cognition/planning/goal_builder.py')
text = GB.read_text(encoding='utf-8')
# Fix flush_intrinsic_goals
text = text.replace('flush_intrinsic_goals(planner)', 'planner._flush_intrinsic_goals()')
GB.write_text(text, encoding='utf-8')

# Fix support_engine.py
SE = Path('village_sim/cognition/planning/support_engine.py')
text = SE.read_text(encoding='utf-8')
# Fix _sync_neural_dag
text = text.replace('sync_neural_dag(planner, agent)', 'planner._sync_neural_dag(agent)')
SE.write_text(text, encoding='utf-8')

print('Fixed specific missing prefixes')
