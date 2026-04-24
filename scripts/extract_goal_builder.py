import ast
import re
from pathlib import Path

SRC = Path(r"village_sim\cognition\planning\planner.py")
text = SRC.read_text(encoding="utf-8")
lines = text.splitlines(keepends=True)

tree = ast.parse(text)
methods = {}
for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef) and node.name == "HTNPlanner":
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                sig_end = item.body[0].lineno - 1
                methods[item.name] = (item, item.lineno, sig_end, item.end_lineno)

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

file_content = [
    "from __future__ import annotations\n",
    "import math\n",
    "from typing import TYPE_CHECKING, Any\n",
    "from village_sim.agents.models import Goal, GoalStatus\n",
    "from village_sim.agents.roles import get_role_profile\n",
    "from village_sim.simulation.coefficients import COEFFICIENTS\n",
    "\n",
    "CO_HTN = COEFFICIENTS['htn']\n",
    "\n",
    "if TYPE_CHECKING:\n",
    "    from village_sim.cognition.planning.planner import HTNPlanner\n",
    "    from village_sim.agents.models import AgentState\n",
    "    from village_sim.cognition.utility import DecisionContext\n",
    "\n\n"
]

replacements = {}

for method_name in GOAL_METHODS:
    if method_name not in methods:
        print(f"Warning: {method_name} not found")
        continue
        
    method_node, start, sig_end, end = methods[method_name]
    method_lines = lines[start - 1 : end]
    sig_lines = lines[start - 1 : sig_end]
    
    new_lines = []
    for i, ln in enumerate(method_lines):
        if i < len(sig_lines):
            sig_text = ln[4:] if ln.startswith("    ") else ln
            if i == 0:
                new_name = method_name[1:] if method_name.startswith("_") else method_name
                sig_text = sig_text.replace(f"def {method_name}(self,", f"def {new_name}(planner: \"HTNPlanner\",")
                sig_text = sig_text.replace(f"def {method_name}(self", f"def {new_name}(planner: \"HTNPlanner\"")
            new_lines.append(sig_text)
        else:
            dedented = ln[4:] if ln.startswith("    ") else ln
            dedented = re.sub(r'\bself\b', 'planner', dedented)
            new_lines.append(dedented)
            
    file_content.extend(new_lines)
    file_content.append("\n\n")
    
    # Replacement for planner.py
    new_name = method_name[1:] if method_name.startswith("_") else method_name
    delegate_lines = []
    delegate_lines.extend(sig_lines)
    
    indent = "        "
    delegate_lines.append(f"{indent}from village_sim.cognition.planning.goal_builder import {new_name}\n")
    
    # Use AST to get argument names reliably
    args = []
    for arg in method_node.args.args:
        if arg.arg == "self":
            continue
        args.append(arg.arg)
    
    # Also handle keyword-only arguments
    for arg in method_node.args.kwonlyargs:
        args.append(arg.arg)
        
    args_str = ", ".join(args)
    if args_str:
        delegate_lines.append(f"{indent}return {new_name}(self, {args_str})\n")
    else:
        delegate_lines.append(f"{indent}return {new_name}(self)\n")
        
    replacements[(start, end)] = delegate_lines

out_path = Path(r"village_sim\cognition\planning\goal_builder.py")
out_path.write_text("".join(file_content), encoding="utf-8")
print(f"Written goal_builder.py")

new_planner_lines = []
i = 0
while i < len(lines):
    replaced = False
    for (start, end), repl_lines in replacements.items():
        if i == start - 1:
            new_planner_lines.extend(repl_lines)
            i = end
            replaced = True
            break
    if not replaced:
        new_planner_lines.append(lines[i])
        i += 1

SRC.with_suffix(".py.bak4").write_text(text, encoding="utf-8")
SRC.write_text("".join(new_planner_lines), encoding="utf-8")
print("Updated planner.py")
