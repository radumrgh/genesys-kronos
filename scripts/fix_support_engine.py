import os, re
from pathlib import Path

SUPPORT_METHODS = [
    "goal_step",
    "add_sibling_goals",
    "merge_metadata",
    "step_metadata",
    "route_trace",
    "belief_signal",
    "location_support_modifier",
    "target_support_modifier",
    "support_trace",
    "causal_bias",
    "counterfactual_bias",
    "norm_compliance_bias",
    "concept_modulation",
    "evaluate_support",
    "strongest_signal",
    "best_nearby_social_target",
    "best_goal_support",
    "preferred_survival_replan",
    "should_proactively_replenish_food",
    "should_replenish_before_eating",
    "goal_support_candidates",
]

# Fix support_engine.py
SE = Path('village_sim/cognition/planning/support_engine.py')
text = SE.read_text(encoding='utf-8')

# 1. Remove leading underscores from function definitions
text = re.sub(r'^(\s*)def _([a-zA-Z0-9_]+)\(', r'\1def \2(', text, flags=re.MULTILINE)

# 2. Ensure all functions take planner: "HTNPlanner" as first argument
def add_planner_to_sig(match):
    indent = match.group(1)
    name = match.group(2)
    args = match.group(3)
    if 'planner: "HTNPlanner"' in args:
        return match.group(0)
    
    if 'self' in args:
        new_args = args.replace('self', 'planner: "HTNPlanner"', 1)
        return f'{indent}def {name}({new_args}'
    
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
    if clean_name not in SUPPORT_METHODS:
        # Also check if it's in GOAL_METHODS or DECOMPOSERS? 
        # For now let's just leave it as planner.method(...) if not in this file.
        return match.group(0)
    
    if args.strip():
        return f'{clean_name}(planner, {args})'
    else:
        return f'{clean_name}(planner)'

text = re.sub(r'planner\._([a-zA-Z0-9_]+)\(([^)]*)\)', fix_internal_calls, text)

# 4. Standalone self -> planner
text = re.sub(r'\bself\b', 'planner', text)

SE.write_text(text, encoding='utf-8')

# Fix planner.py
P = Path('village_sim/cognition/planning/planner.py')
p_text = P.read_text(encoding='utf-8')

# Fix return calls to ensure they pass self and use non-underscore names
def ensure_self_in_call(match):
    name = match.group(1)
    args = match.group(2)
    clean_name = name[1:] if name.startswith('_') else name
    if clean_name not in SUPPORT_METHODS:
        return match.group(0)
    
    if not args.strip():
        return f'return {clean_name}(self)'
    
    first_arg = args.split(',')[0].strip()
    if first_arg == 'self':
        # Just ensure the name is correct
        return f'return {clean_name}({args})'
    
    return f'return {clean_name}(self, {args})'

# Surgical replacement for SUPPORT_METHODS only in planner.py
for method in SUPPORT_METHODS:
    # Match both with and without underscore
    for prefix in ["", "_"]:
        pattern = r'return ' + prefix + method + r'\(([^)]*)\)'
        p_text = re.sub(pattern, lambda m: ensure_self_in_call(re.match(r'return (' + prefix + method + r')\(([^)]*)\)', m.group(0))), p_text)

# Also fix the imports in planner.py for support_engine
p_text = re.sub(r'from village_sim\.cognition\.planning\.support_engine import _([a-zA-Z0-9_]+)', 
                r'from village_sim.cognition.planning.support_engine import \1', p_text)

P.write_text(p_text, encoding='utf-8')

print('Surgical fixes applied to support_engine and planner')
