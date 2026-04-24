import os, re
from pathlib import Path

# Fix support_engine.py name clashes
SE = Path('village_sim/cognition/planning/support_engine.py')
text = SE.read_text(encoding='utf-8')

# Fix strongest_signal clash
text = text.replace('strongest_signal = strongest_signal(planner, context)', 
                    'signal = strongest_signal(planner, context)')
# Update usage of 'strongest_signal' variable to 'signal' in goal_support_candidates
# It's used in several places in that function
text = text.replace('if strongest_signal is not None:', 'if signal is not None:')
text = text.replace('if strongest_signal.location_key == current_location:', 'if signal.location_key == current_location:')
text = text.replace('situational_bonus=strongest_signal.intensity * 0.10,', 'situational_bonus=signal.intensity * 0.10,')
text = text.replace('target_location=strongest_signal.location_key,', 'target_location=signal.location_key,')
text = text.replace('situational_bonus=strongest_signal.intensity * 0.08,', 'situational_bonus=signal.intensity * 0.08,')

# Fix route_trace clash (arg name vs function name)
text = text.replace('route_trace: dict[str, Any] | None = None', 'trace_data: dict[str, Any] | None = None')
text = text.replace('merge_metadata(planner, base_metadata, route_trace)', 'merge_metadata(planner, base_metadata, trace_data)')

SE.write_text(text, encoding='utf-8')

print('Fixed name clashes in support_engine.py')
