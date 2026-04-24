import ast
import re
from pathlib import Path

P = Path('village_sim/cognition/planning/planner.py')
text = P.read_text(encoding='utf-8')
lines = text.splitlines(keepends=True)

tree = ast.parse(text)
replacements = {}

for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef) and node.name == "HTNPlanner":
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                # Check if it's a delegation method
                # (body starts with an import from village_sim.cognition.planning)
                if len(item.body) >= 2:
                    first = item.body[0]
                    if isinstance(first, ast.ImportFrom) and "village_sim.cognition.planning" in first.module:
                        # This is a delegation method
                        start = item.lineno
                        end = item.end_lineno
                        sig_end = item.body[0].lineno - 1
                        
                        sig_lines = lines[start - 1 : sig_end]
                        body_lines = lines[sig_end : end]
                        
                        # Fix signature: ensure 'self' is the first argument
                        has_self = False
                        if item.args.args and item.args.args[0].arg == 'self':
                            has_self = True
                        
                        new_sig_lines = []
                        if not has_self:
                            first_line = sig_lines[0]
                            if '(' in first_line:
                                if '()' in first_line:
                                    new_sig_lines.append(first_line.replace('()', '(self)'))
                                else:
                                    new_sig_lines.append(first_line.replace('(', '(self, '))
                            new_sig_lines.extend(sig_lines[1:])
                        else:
                            new_sig_lines = sig_lines
                        
                        # Fix body: ensure 'self' is passed to the delegated function
                        new_body_lines = []
                        for ln in body_lines:
                            if 'return ' in ln and '(' in ln:
                                if '(self' not in ln:
                                    if '()' in ln:
                                        ln = ln.replace('()', '(self)')
                                    else:
                                        ln = ln.replace('(', '(self, ')
                            new_body_lines.append(ln)
                        
                        # Remove @staticmethod decorator if present
                        actual_start = start
                        for i in range(start - 2, start - 5, -1):
                            if i >= 0 and '@staticmethod' in lines[i]:
                                actual_start = i + 1
                                break
                        
                        replacements[(actual_start, end)] = new_sig_lines + new_body_lines

new_lines = []
i = 0
while i < len(lines):
    replaced = False
    for (start, end), repl in replacements.items():
        if i == start - 1:
            new_lines.extend(repl)
            i = end
            replaced = True
            break
    if not replaced:
        new_lines.append(lines[i])
        i += 1

P.write_text("".join(new_lines), encoding='utf-8')
print('Fixed all delegation methods in planner.py')
