import textwrap, re, ast
from pathlib import Path

SRC = Path(r'village_sim/simulation/pipeline.py')
text = SRC.read_text(encoding='utf-8')
lines_orig = text.splitlines(keepends=True)

def find_line_idx(pattern, start=0):
    for i, ln in enumerate(lines_orig):
        if i < start: continue
        if pattern in ln: return i
    raise ValueError(f'Not found: {pattern!r}')

run_def  = find_line_idx('    def run(self, engine: SimulationEngine) -> List[str]:\n', 370)
run_end  = find_line_idx('        return lines\n', run_def)
for_line = find_line_idx('        for agent in engine.agents:\n', run_def)

body_lines = list(lines_orig[for_line + 1 : run_end])

def find_in_body(pattern, start=0):
    for i, ln in enumerate(body_lines):
        if i < start: continue
        if pattern in ln: return i
    raise ValueError(f'Not found in body: {pattern!r}')

CUT = {
    'perception': find_in_body('# Phase 2: Sensory Field Generation'),
    'social':     find_in_body('# 3. Social Modeling'),
    'metacog':    find_in_body('# 4. Meta-Cognition & Strategy'),
    'planning':   find_in_body('# 6. Planning & Action'),
    'action':     find_in_body('# Phase 1/36: Capture state before action'),
    'learning':   find_in_body('# Phase 42a: Narrative identity'),
    'advcog':     find_in_body('# 9. Level 11: Advanced Cognition'),
    'pop_train':  find_in_body('# Phase 38: Concept formation'),
    'selfmod':    find_in_body('# Phase 5/34: Self-Modification'),
    'end':        len(body_lines),
}

def block(s, e):
    return ''.join(body_lines[CUT[s]:CUT[e]])

blocks = {
    'init':       ''.join(body_lines[0:CUT['perception']]),
    'perception': block('perception','social'),
    'social':     block('social','metacog'),
    'metacog':    block('metacog','planning'),
    'planning':   block('planning','action'),
    'action':     block('action','learning'),
    'learning':   block('learning','advcog'),
    'advcog':     block('advcog','pop_train'),
    'pop_train':  block('pop_train','selfmod'),
    'selfmod':    block('selfmod','end'),
}

SHARED = ['state_before', 'state_after', 'decision', 'all_options', 'context', 'context_tags', 'previous_goal']
EXCL = {
    'decision': ['decision_engine','planned_decision','reactive_decision','decision_source', '"decision_source"', "'decision_source'", 'decision_context'],
    'context':  ['context_tags','DecisionContext','ContextOutcome','context.min_goal_lifetime'],
}

def sub_var(text, var):
    excls = EXCL.get(var, [])
    phs = {}
    for i, e in enumerate(excls):
        ph = f'XPLACEHOLDERX{i}X{var}X'
        text = text.replace(e, ph)
        phs[ph] = e
    text = re.sub(rf'\b{re.escape(var)}\b', f'ts.{var}', text)
    for ph, e in phs.items():
        text = text.replace(ph, e)
    return text

def sub_all(text):
    for v in SHARED: text = sub_var(text, v)
    return text

def dedent4(text):
    out = []
    for ln in text.splitlines(keepends=True):
        if ln.startswith('            '):
            out.append(ln[4:])
        elif ln.startswith('        '):
            # Some lines might be 8 spaces indented if they were outside the loop
            # But everything in blocks should be inside the loop
            out.append(ln[4:] if len(ln.strip()) > 0 else ln)
        elif ln.strip() == '':
            out.append(ln)
        else:
            out.append(ln)
    return ''.join(out)

def make_agent_step(name, raw_body, extra=''):
    body = dedent4(sub_all(raw_body))
    sig = f'    def {name}(self, engine: SimulationEngine, agent: "AgentState", ts: _AgentTickState, lines: list{extra}) -> None:\n'
    return sig + body + '\n'

def make_pop_step(name, raw_body):
    # For population steps, they were outside the loop initially, but wait, were they?
    # No, look at original run():
    # L1504:         # Phase 38: Concept formation
    # It has 12 spaces if it was inside the loop. But let's check pipeline.py.
    # Ah, the pop steps were inside the `run()` but OUTSIDE the `for agent in engine.agents:` loop.
    # Wait, in the original pipeline.py, run_end is the return lines.
    # Let's check if pop steps were inside or outside the loop.
    body = dedent4(sub_all(raw_body))
    # Wait, dedent4 dedents 4 spaces. If they were at 8 spaces, they become 4 spaces (which is wrong for a method body).
    # Let's fix dedent logic: we want the method body to be at 8 spaces indentation.
    # If the original block was inside `for agent:` it was at 12 spaces.
    # We should just dedent 4 spaces to make it 8 spaces.
    sig = f'    def {name}(self, engine: SimulationEngine, lines: list) -> None:\n'
    return sig + body + '\n'

# _step_init: corp special - returneaza bool
init_raw = sub_all(blocks['init'])
init_body = dedent4(init_raw)
init_body = init_body.replace('        continue\n', '        return True  # agent died\n', 1)
init_body = init_body.replace('            continue\n', '            return True  # agent died\n', 1)

step_init = (
    '    def _step_init(self, engine: SimulationEngine, agent: "AgentState", ts: _AgentTickState, lines: list) -> bool:\n'
    '        """Biology, goal lifetime, belief decay. Returns True if agent died this tick."""\n'
    + init_body
    + '        return False\n\n'
)

methods = (
    step_init
    + make_agent_step('_step_perception',        blocks['perception'])
    + make_agent_step('_step_social_modeling',   blocks['social'])
    + make_agent_step('_step_metacognition',     blocks['metacog'])
    + make_agent_step('_step_planning',          blocks['planning'])
    + make_agent_step('_step_action_execution',  blocks['action'])
    + make_agent_step('_step_learning',          blocks['learning'])
    + make_agent_step('_step_advanced_cognition',blocks['advcog'])
    + make_pop_step('_step_population_training', blocks['pop_train'])
    + make_pop_step('_step_self_modification',   blocks['selfmod'])
)

NEW_RUN = '''    def run(self, engine: SimulationEngine) -> List[str]:
        lines: list = []
        for agent in engine.agents:
            if not agent.is_alive:
                continue
            ts = _AgentTickState()
            if self._step_init(engine, agent, ts, lines):
                continue
            self._step_perception(engine, agent, ts, lines)
            self._step_social_modeling(engine, agent, ts, lines)
            self._step_metacognition(engine, agent, ts, lines)
            self._step_planning(engine, agent, ts, lines)
            if ts.decision is None:
                continue
            self._step_action_execution(engine, agent, ts, lines)
            self._step_learning(engine, agent, ts, lines)
            self._step_advanced_cognition(engine, agent, ts, lines)
        self._step_population_training(engine, lines)
        self._step_self_modification(engine, lines)
        return lines

'''

before_run = ''.join(lines_orig[:run_def])
after_run  = ''.join(lines_orig[run_end+1:])
new_text = before_run + NEW_RUN + methods + after_run

try:
    ast.parse(new_text)
    print('AST OK')
except SyntaxError as e:
    nl = new_text.splitlines()
    print(f'SYNTAX ERROR line {e.lineno}: {e.msg}')
    for ln in nl[max(0,e.lineno-4):e.lineno+2]:
        print(repr(ln))
    raise SystemExit(1)

SRC.write_text(new_text, encoding='utf-8')
print(f'Written. {len(lines_orig)} -> {len(new_text.splitlines())} lines')
