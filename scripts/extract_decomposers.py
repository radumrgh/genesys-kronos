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
                # signature ends where the body begins
                sig_end = item.body[0].lineno - 1
                methods[item.name] = (item.lineno, sig_end, item.end_lineno)

GROUPS = {
    "food": ["_decompose_get_food", "_choose_food_route"],
    "rest": ["_decompose_rest", "_choose_rest_route"],
    "social": ["_decompose_socialize", "_choose_social_route"],
    "explore": ["_decompose_explore", "_choose_explore_route"],
    "wealth": ["_decompose_accumulate_wealth", "_choose_wealth_route"],
    "knowledge": ["_decompose_seek_knowledge", "_choose_knowledge_route"],
    "family": ["_decompose_form_family"],
    "experiment": ["_decompose_experiment", "_decompose_pray"],
    "misc": ["_decompose_mischief", "_decompose_welfare", "_decompose_craft", "_decompose_build"],
}

extracted_files = {}
replacements = {}

for module_name, method_names in GROUPS.items():
    file_content = [
        "from __future__ import annotations\n",
        "from typing import TYPE_CHECKING, Optional, Any\n",
        "import random\n",
        "from village_sim.agents.models import Goal, GoalStatus\n",
        "from village_sim.cognition.utility import ActionProposal\n",
        "from village_sim.simulation.coefficients import COEFFICIENTS\n",
        "\n",
        "if TYPE_CHECKING:\n",
        "    from village_sim.cognition.planning.planner import HTNPlanner\n",
        "    from village_sim.agents.models import AgentState\n",
        "\n\n"
    ]
    
    for method_name in method_names:
        if method_name not in methods:
            continue
            
        start, sig_end, end = methods[method_name]
        method_lines = lines[start - 1 : end]
        sig_lines = lines[start - 1 : sig_end]
        
        # New function lines
        new_lines = []
        for i, ln in enumerate(method_lines):
            # For the signature, we want to replace 'def _method(self' with 'def method(planner'
            if i < len(sig_lines):
                sig_text = ln[4:] if ln.startswith("    ") else ln
                if i == 0:
                    new_name = method_name[1:] if method_name.startswith("_") else method_name
                    sig_text = sig_text.replace(f"def {method_name}(self,", f"def {new_name}(planner: \"HTNPlanner\",")
                    sig_text = sig_text.replace(f"def {method_name}(self", f"def {new_name}(planner: \"HTNPlanner\"")
                else:
                    pass # keep other parts of signature
                new_lines.append(sig_text)
            else:
                dedented = ln[4:] if ln.startswith("    ") else ln
                dedented = re.sub(r'\bself\.', 'planner.', dedented)
                new_lines.append(dedented)
                
        file_content.extend(new_lines)
        file_content.append("\n\n")
        
        # Prepare replacement for planner.py
        new_name = method_name[1:] if method_name.startswith("_") else method_name
        delegate_lines = []
        delegate_lines.extend(sig_lines) # keep full original signature
        
        indent = "        "
        delegate_lines.append(f"{indent}from village_sim.cognition.planning.decomposers.{module_name} import {new_name}\n")
        
        # Extract arguments from the full signature text
        full_sig_text = "".join(sig_lines)
        arg_str = full_sig_text.split("(", 1)[1].rsplit(")", 1)[0]
        args = []
        for p in arg_str.split(","):
            p = p.strip()
            # remove defaults or type hints
            arg_name = p.split(":")[0].split("=")[0].strip()
            if not arg_name or arg_name == "self" or arg_name == "*": continue
            args.append(arg_name)
            
        args_str = ", ".join(args)
        if args_str:
            delegate_lines.append(f"{indent}return {new_name}(self, {args_str})\n")
        else:
            delegate_lines.append(f"{indent}return {new_name}(self)\n")
            
        replacements[(start, end)] = delegate_lines

    extracted_files[module_name] = "".join(file_content)

out_dir = Path(r"village_sim\cognition\planning\decomposers")
out_dir.mkdir(parents=True, exist_ok=True)
for module_name, content in extracted_files.items():
    (out_dir / f"{module_name}.py").write_text(content, encoding="utf-8")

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

SRC.with_suffix(".py.bak2").write_text(text, encoding="utf-8")
SRC.write_text("".join(new_planner_lines), encoding="utf-8")
print("Updated planner.py")
