import os, re
from pathlib import Path

GOAL_METHODS = [
    "generate_high_level_goals",
    "build_goal_weights",
    "survival_weight",
    "apply_ambition_weights",
    "apply_despair_override",
    "add_role_goals",
    "add_weighted_goal",
    "add_weighted_survival_goals",
    "can_experiment",
    "has_salient_signal_nearby",
    "add_experiment_goal",
    "add_prayer_goal",
    "add_reproduction_goal",
    "population_pressure_priority",
    "best_social_target",
    "add_social_and_explore_goals",
    "add_redstone_goal",
    "add_intrinsic_goals",
    "track_intrinsic_completion",
    "apply_contextual_goal_biases",
]

# Fix goal_builder.py
GB = Path('village_sim/cognition/planning/goal_builder.py')
text = GB.read_text(encoding='utf-8')

# 1. Remove leading underscores from function definitions
text = re.sub(r'^(\s*)def _([a-zA-Z0-9_]+)\(', r'\1def \2(', text, flags=re.MULTILINE)

# 2. Ensure all functions take planner: "HTNPlanner" as first argument
def add_planner_to_sig(match):
    indent = match.group(1)
    name = match.group(2)
    args = match.group(3)
    if 'planner: "HTNPlanner"' in args:
        return match.group(0)
    
    # If it was 'self', replace it
    if 'self' in args:
        new_args = args.replace('self', 'planner: "HTNPlanner"', 1)
        return f'{indent}def {name}({new_args}'
    
    # Otherwise prepend it
    if args.strip():
        return f'{indent}def {name}(planner: "HTNPlanner", {args}'
    else:
        return f'{indent}def {name}(planner: "HTNPlanner")'

text = re.sub(r'^(\s*)def ([a-zA-Z0-9_]+)\(([^)]*)', add_planner_to_sig, text, flags=re.MULTILINE)

# 3. Fix internal calls: planner._method(...) -> method(planner, ...)
def fix_internal_calls(match):
    name = match.group(1)
    args = match.group(2)
    clean_name = name[1:] if name.startswith('_') else name
    # We only care about methods that are now standalone functions in this file
    if clean_name not in GOAL_METHODS:
        return match.group(0)
    
    if args.strip():
        return f'{clean_name}(planner, {args})'
    else:
        return f'{clean_name}(planner)'

text = re.sub(r'planner\._([a-zA-Z0-9_]+)\(([^)]*)\)', fix_internal_calls, text)

# 4. Standalone self -> planner
text = re.sub(r'\bself\b', 'planner', text)

GB.write_text(text, encoding='utf-8')

# Fix planner.py
P = Path('village_sim/cognition/planning/planner.py')
p_text = P.read_text(encoding='utf-8')

# Fix generate_high_level_goals call to use keyword arguments
p_text = p_text.replace(
    'return generate_high_level_goals(self, agent, agents, context, forced_goal_name, forced_goal_metadata)',
    'return generate_high_level_goals(self, agent, agents, context, forced_goal_name=forced_goal_name, forced_goal_metadata=forced_goal_metadata)'
)

# Fix other return calls to ensure they pass self
def ensure_self_in_call(match):
    name = match.group(1)
    args = match.group(2)
    if name not in GOAL_METHODS:
        return match.group(0)
    
    if not args.strip():
        return f'return {name}(self)'
    
    # Check if first arg is already self
    first_arg = args.split(',')[0].strip()
    if first_arg == 'self':
        return match.group(0)
    
    return f'return {name}(self, {args})'

# Surgical replacement for GOAL_METHODS only
for method in GOAL_METHODS:
    pattern = r'return ' + method + r'\(([^)]*)\)'
    p_text = re.sub(pattern, lambda m: ensure_self_in_call(re.match(r'return (' + method + r')\(([^)]*)\)', m.group(0))), p_text)

P.write_text(p_text, encoding='utf-8')

print('Surgical fixes applied successfully')
