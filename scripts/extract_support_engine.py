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

SUPPORT_METHODS = [
    "_goal_step",
    "_add_sibling_goals",
    "_merge_metadata",
    "_step_metadata",
    "_route_trace",
    "_belief_signal",
    "_location_support_modifier",
    "_target_support_modifier",
    "_support_trace",
    "_causal_bias",
    "_counterfactual_bias",
    "_norm_compliance_bias",
    "_concept_modulation",
    "_evaluate_support",
    "_strongest_signal",
    "_best_nearby_social_target",
    "_best_goal_support",
    "_preferred_survival_replan",
    "_should_proactively_replenish_food",
    "_should_replenish_before_eating",
    "_goal_support_candidates",
]

# We need to make sure we are not trying to extract something that is already a delegation
# (though it wouldn't hurt much, just add another layer)
# But let's check the body of the methods.
def is_delegation(node):
    if len(node.body) < 2: return False
    # Check if first line is an import and second is a return
    # This is a bit simplified but works for our pattern
    first = node.body[0]
    if not (isinstance(first, ast.ImportFrom) and "village_sim.cognition.planning" in first.module):
        return False
    return True

actual_extract = []
for m in SUPPORT_METHODS:
    if m in methods and not is_delegation(methods[m][0]):
        actual_extract.append(m)

file_content = [
    "from __future__ import annotations\n",
    "import math\n",
    "import random\n",
    "from typing import TYPE_CHECKING, Any, Optional\n",
    "from village_sim.agents.models import Goal, GoalStatus\n",
    "from village_sim.cognition.utility import ActionProposal\n",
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

for method_name in actual_extract:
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
    
    new_name = method_name[1:] if method_name.startswith("_") else method_name
    delegate_lines = []
    delegate_lines.extend(sig_lines)
    
    indent = "        "
    delegate_lines.append(f"{indent}from village_sim.cognition.planning.support_engine import {new_name}\n")
    
    args = []
    for arg in method_node.args.args:
        if arg.arg == "self": continue
        args.append(arg.arg)
    for arg in method_node.args.kwonlyargs:
        args.append(f"{arg.arg}={arg.arg}") # Always use keywords for kwonly
        
    args_str = ", ".join(args)
    if args_str:
        delegate_lines.append(f"{indent}return {new_name}(self, {args_str})\n")
    else:
        delegate_lines.append(f"{indent}return {new_name}(self)\n")
        
    replacements[(start, end)] = delegate_lines

out_path = Path(r"village_sim\cognition\planning\support_engine.py")
out_path.write_text("".join(file_content), encoding="utf-8")
print(f"Written support_engine.py")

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

SRC.with_suffix(".py.bak5").write_text(text, encoding="utf-8")
SRC.write_text("".join(new_planner_lines), encoding="utf-8")
print("Updated planner.py")
