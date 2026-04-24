import ast
import re
from pathlib import Path

GOAL_METHODS = [
    "_generate_high_level_goals",
    "_build_goal_weights",
    "_survival_weight",
    "_apply_ambition_weights",
    "_apply_despair_override",
    "_add_role_goals",
    "_add_weighted_goal",
    "_add_weighted_survival_goals",
    "_can_experiment",
    "_has_salient_signal_nearby",
    "_add_experiment_goal",
    "_add_prayer_goal",
    "_add_reproduction_goal",
    "_population_pressure_priority",
    "_best_social_target",
    "_add_social_and_explore_goals",
    "_add_redstone_goal",
    "_add_intrinsic_goals",
    "_track_intrinsic_completion",
    "_apply_contextual_goal_biases",
]

P = Path('village_sim/cognition/planning/planner.py')
text = P.read_text(encoding='utf-8')
lines = text.splitlines(keepends=True)

tree = ast.parse(text)
methods = {}
for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef) and node.name == "HTNPlanner":
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                # find decorators
                decorators = []
                for dec in item.decorator_list:
                    if isinstance(dec, ast.Name) and dec.id == 'staticmethod':
                        decorators.append('staticmethod')
                
                sig_end = item.body[0].lineno - 1
                methods[item.name] = (item, item.lineno, sig_end, item.end_lineno, decorators)

replacements = {}

for method_name in GOAL_METHODS:
    if method_name not in methods: continue
    
    method_node, start, sig_end, end, decorators = methods[method_name]
    
    # We want to replace the whole method (including decorators)
    # The actual start line might be before 'start' if there are decorators
    actual_start = start
    if decorators:
        # Simplistic approach: just look at lines before start
        for i in range(start - 2, start - 5, -1):
            if i >= 0 and '@staticmethod' in lines[i]:
                actual_start = i + 1
                break

    sig_lines = lines[start - 1 : sig_end]
    new_name = method_name[1:] if method_name.startswith("_") else method_name
    
    delegate_lines = []
    # If it was a staticmethod, we'll keep the signature but maybe add self if it didn't have it
    # Actually, we already established we want them to take 'self' (as planner) in the delegation
    
    # Check if first arg is self
    has_self = False
    if method_node.args.args and method_node.args.args[0].arg == 'self':
        has_self = True
    
    first_sig_line = sig_lines[0]
    if not has_self:
        # Add self to signature
        if '(' in first_sig_line:
            if '()' in first_sig_line:
                first_sig_line = first_sig_line.replace('()', '(self)')
            else:
                first_sig_line = first_sig_line.replace('(', '(self, ')
    
    delegate_lines.append(first_sig_line)
    delegate_lines.extend(sig_lines[1:])
    
    indent = "        "
    delegate_lines.append(f"{indent}from village_sim.cognition.planning.goal_builder import {new_name}\n")
    
    args = []
    for arg in method_node.args.args:
        if arg.arg == "self": continue
        args.append(arg.arg)
    for arg in method_node.args.kwonlyargs:
        args.append(f"{arg.arg}={arg.arg}")
        
    args_str = ", ".join(args)
    if args_str:
        delegate_lines.append(f"{indent}return {new_name}(self, {args_str})\n")
    else:
        delegate_lines.append(f"{indent}return {new_name}(self)\n")
        
    replacements[(actual_start, end)] = delegate_lines

new_lines = []
i = 0
while i < len(lines):
    replaced = False
    for (start, end), repl_lines in replacements.items():
        if i == start - 1:
            new_lines.extend(repl_lines)
            i = end
            replaced = True
            break
    if not replaced:
        new_lines.append(lines[i])
        i += 1

P.write_text("".join(new_lines), encoding='utf-8')
print('Re-delegated goal builder methods and removed staticmethods')
