'use strict';

const $ = id => document.getElementById(id);

const MAX_POINTS = 500;
const MAX_LOG_ENTRIES = 1000;
const ROUTINE_EVENTS = new Set(['action_move', 'goal_change']);
const PLACES = ['house', 'field', 'tavern', 'well', 'forest', 'quarry', 'meadow', 'archive', 'shrine'];

let state = null;          // the last state the server sent
let runId = null;          // changes when a new village starts
let loggedTick = -1;       // events up to this tick are in the log
let selectedId = null;
let running = false;
const tokens = new Map();  // agent_id -> element on the map
const history = { tick: [], population: [], hunger: [], energy: [], food: [], stability: [], conflict: [] };

const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const percent = value => `${Math.round((value ?? 0) * 100)}%`;
const words = value => escapeHTML(String(value ?? '').replaceAll('_', ' '));
const mean = values => values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0;
const activeTab = () => document.querySelector('.nav-btn.active').dataset.tab;
const orNone = (rows, message) => rows.length ? rows.join('') : `<p class="muted">${message}</p>`;

// --- Server connection ---

const socket = io({ transports: ['websocket', 'polling'] });
socket.on('connect', () => notify(''));
socket.on('disconnect', () => { setRunning(false); notify('Connection to the server lost. Trying again.'); });
socket.on('connect_error', () => notify('Cannot reach the server. Trying again.'));
socket.on('server_error', ({ message }) => { setBusy(false); notify(message); });
socket.on('auto_run', ({ running }) => setRunning(running));
socket.on('state_update', update);

function notify(message) {
    $('notice').textContent = message;
    $('notice').hidden = !message;
}

function setRunning(value) {
    running = value;
    $('btn-play').textContent = value ? 'Pause' : 'Run';
}

function setBusy(value) {
    $('btn-step').disabled = $('btn-reset').disabled = value;
}

$('btn-play').onclick = () => { notify(''); socket.emit('auto_tick', { enabled: !running }); };
$('btn-step').onclick = () => { notify(''); setBusy(true); socket.emit('auto_tick', { enabled: false }); socket.emit('tick'); };
$('btn-reset').onclick = () => { notify(''); setBusy(true); socket.emit('reset', { scenario: $('scenario').value }); };

fetch('api/scenarios').then(response => response.json()).then(scenarios => {
    $('scenario').innerHTML = scenarios.map(s =>
        `<option value="${escapeHTML(s.key)}" title="${escapeHTML(s.description)}">${escapeHTML(s.label)}</option>`).join('');
    if (state) $('scenario').value = state.scenario_name;
});

// --- State updates ---

function update(next) {
    if (next.run_id !== runId) startNewRun(next);
    state = next;
    setBusy(false);

    const alive = state.agents.filter(agent => agent.is_alive);
    $('tick').textContent = state.tick;
    $('clock').textContent = `${String(state.hour_of_day).padStart(2, '0')}:00 ${state.is_night ? 'night' : 'day'}`;
    $('met-alive').textContent = alive.length;
    $('met-dead').textContent = state.agents.length - alive.length;
    $('met-health').textContent = percent(mean(alive.map(a => a.health)));
    $('met-hunger').textContent = percent(mean(alive.map(a => a.hunger)));
    $('met-stability').textContent = (state.metrics.stability_score ?? 0).toFixed(2);
    $('met-conflict').textContent = (state.metrics.conflict_rate ?? 0).toFixed(2);

    record(alive);
    logEvents();
    drawAgents();
    renderInspector();
    renderTab();
}

function startNewRun(next) {
    runId = next.run_id;
    loggedTick = -1;
    selectedId = null;
    Object.values(history).forEach(series => { series.length = 0; });
    $('event-log').replaceChildren();
    $('scenario').value = next.scenario_name;
    tokens.forEach(token => token.remove());
    tokens.clear();
    drawMap(next.world);
}

function record(alive) {
    if (history.tick.at(-1) === state.tick) return;
    const point = {
        tick: state.tick,
        population: alive.length,
        hunger: mean(alive.map(a => a.hunger)) * 100,
        energy: mean(alive.map(a => a.energy)) * 100,
        food: alive.reduce((sum, a) => sum + (a.inventory.food ?? 0), 0),
        stability: state.metrics.stability_score ?? 0,
        conflict: state.metrics.conflict_rate ?? 0,
    };
    for (const [name, series] of Object.entries(history)) {
        series.push(point[name]);
        if (series.length > MAX_POINTS) series.shift();
    }
}

function logEvents() {
    // The server sends recent events newest first. All events of a tick arrive together.
    const fresh = state.recent_events.filter(event => event.tick > loggedTick);
    loggedTick = state.tick;
    $('event-log').prepend(...fresh.map(event => {
        const entry = document.createElement('div');
        entry.className = 'log-entry';
        entry.classList.toggle('important', event.emotional_intensity > 0.7);
        entry.classList.toggle('routine', ROUTINE_EVENTS.has(event.event_type));
        entry.innerHTML = `<span class="muted mono-data">${event.tick}</span> ${escapeHTML(event.summary)}`;
        return entry;
    }));
    while ($('event-log').childElementCount > MAX_LOG_ENTRIES) $('event-log').lastElementChild.remove();
}

$('hide-routine').onchange = event => $('event-log').classList.toggle('hide-routine', event.target.checked);

// --- Map ---

function place(element, x, y) {
    element.style.left = `calc(var(--cell-w) * ${x})`;
    element.style.top = `calc(var(--cell-h) * ${y})`;
}

function drawMap(world) {
    const board = $('village-board');
    board.style.setProperty('--cols', world.width);
    board.style.setProperty('--rows', world.height);
    board.querySelectorAll('.world-cell').forEach(cell => cell.remove());
    for (const location of Object.values(world.locations)) {
        for (const { x, y } of location.cells) {
            const cell = document.createElement('div');
            cell.className = 'world-cell';
            cell.title = location.label;
            cell.style.background = `var(--${location.kind})`;
            place(cell, x, y);
            board.append(cell);
        }
    }
}

function drawAgents() {
    for (const agent of state.agents) {
        let token = tokens.get(agent.agent_id);
        if (!token) {
            token = document.createElement('button');
            token.className = 'agent-token';
            token.innerHTML = `<span class="agent-label">${escapeHTML(agent.name)}</span>`;
            token.onclick = () => select(agent.agent_id);
            $('village-board').append(token);
            tokens.set(agent.agent_id, token);
        }
        place(token, agent.position.x, agent.position.y);
        token.classList.toggle('selected', agent.agent_id === selectedId);
        token.classList.toggle('dead', !agent.is_alive);
    }
}

$('map-legend').innerHTML = PLACES.map(kind =>
    `<span class="legend-item"><span class="legend-swatch" style="background: var(--${kind})"></span>${kind}</span>`).join('')
    + '<span class="legend-item"><span class="legend-swatch round" style="background: var(--accent-cyan)"></span>villager</span>'
    + '<span class="legend-item"><span class="legend-swatch round" style="background: #475569"></span>dead</span>';

// --- Villager details ---

function select(id) {
    selectedId = id;
    drawAgents();
    renderInspector();
}

function renderInspector() {
    const agent = state?.agents.find(a => a.agent_id === selectedId);
    if (!agent) {
        $('inspector').innerHTML = '<p class="muted">Select a villager on the map or in the Population tab.</p>';
        return;
    }
    const names = Object.fromEntries(state.agents.map(a => [a.agent_id, a.name]));
    const vital = (label, value) =>
        `<div class="vital"><span>${label}<b>${percent(value)}</b></span><i style="--value: ${percent(value)}"></i></div>`;
    const facts = (title, rows, none) =>
        `<div class="facts"><h4>${title}</h4><ul>${orNone(rows, none)}</ul></div>`;
    const beliefs = (agent.beliefs ?? []).filter(b => b.confidence > 0).slice(0, 6);

    $('inspector').innerHTML = `
        <div class="villager-name">
            <h3>${escapeHTML(agent.name)}</h3>
            <span class="muted">${words(agent.role)}, age ${agent.age}${agent.is_alive ? '' : ', <span class="text-danger">dead</span>'}</span>
        </div>
        <div class="vitals">
            ${vital('Health', agent.health)}${vital('Energy', agent.energy)}
            ${vital('Hunger', agent.hunger)}${vital('Fatigue', agent.fatigue)}
        </div>
        ${facts('Now', [
            `<li><span class="muted">Goal</span>${words(agent.goal)}</li>`,
            `<li><span class="muted">Last action</span>${words(agent.last_action)}</li>`,
            `<li><span class="muted">Controller</span>${words(agent.controller_type)}</li>`,
        ])}
        <div class="facts"><h4>Carries</h4><div class="pills">${orNone(
            Object.entries(agent.inventory).filter(([, count]) => count > 0)
                .map(([item, count]) => `<span class="pill">${words(item)} ${count}</span>`), 'Nothing')}</div></div>
        <div class="facts"><h4>Emotions</h4><div class="pills">${
            Object.entries(agent.emotions ?? {}).map(([name, value]) => `<span class="pill">${words(name)} ${percent(value)}</span>`).join('')}</div></div>
        ${facts('Trusts most', (agent.top_trust ?? []).slice(0, 3).map(t =>
            `<li>${escapeHTML(names[t.target_id] ?? t.target_id)}<span>${percent(t.trust)}</span></li>`), 'Nobody yet')}
        ${facts('Believes', beliefs.map(b =>
            `<li>${words(names[b.subject] ?? b.subject)} ${words(b.predicate)} ${words(b.object)}<span>${percent(b.confidence)}</span></li>`), 'Nothing with any confidence')}
        ${facts('Learned rules', (agent.rules ?? []).map(r =>
            `<li>${escapeHTML(r.rule_text)}<span>${percent(r.confidence)}</span></li>`), 'None yet')}`;
}

// --- Tabs ---

document.querySelectorAll('.nav-btn').forEach(button => {
    button.onclick = () => {
        document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b === button));
        document.querySelectorAll('.tab-content').forEach(tab =>
            tab.classList.toggle('active', tab.id === `tab-${button.dataset.tab}`));
        renderTab();
    };
});

function renderTab() {
    if (!state) return;
    const render = { population: renderPopulation, culture: renderCulture, charts: renderCharts }[activeTab()];
    render?.();
}

$('agent-search').oninput = renderTab;
$('role-filter').onchange = renderTab;
$('population-body').onclick = event => {
    const id = event.target.dataset.agent;
    if (!id) return;
    select(id);
    document.querySelector('[data-tab="map"]').click();
};

function renderPopulation() {
    const filter = $('role-filter');
    const roles = [...new Set(state.agents.map(a => a.role))].sort();
    if (filter.dataset.roles !== roles.join()) {
        const chosen = filter.value;
        filter.innerHTML = '<option value="">All roles</option>'
            + roles.map(role => `<option value="${escapeHTML(role)}">${words(role)}</option>`).join('');
        filter.value = roles.includes(chosen) ? chosen : '';
        filter.dataset.roles = roles.join();
    }
    const search = $('agent-search').value.trim().toLowerCase();
    const shown = state.agents.filter(a =>
        a.name.toLowerCase().includes(search) && (!filter.value || a.role === filter.value));
    $('population-body').innerHTML = shown.map(a => `
        <tr>
            <td><button class="link" data-agent="${escapeHTML(a.agent_id)}">${escapeHTML(a.name)}</button></td>
            <td>${words(a.role)}</td>
            <td class="${a.is_alive ? 'text-success' : 'text-danger'}">${a.is_alive ? 'alive' : 'dead'}</td>
            <td>${percent(a.health)}</td><td>${percent(a.energy)}</td><td>${percent(a.hunger)}</td>
            <td>${a.age}</td><td>${words(a.goal)}</td><td>${words(a.last_action)}</td>
        </tr>`).join('') || '<tr><td colspan="9" class="muted">Nobody matches.</td></tr>';
}

function renderCulture() {
    const mind = state.collective_mind ?? {};
    const names = Object.fromEntries(state.agents.map(a => [a.agent_id, a.name]));
    const row = (text, value) => `<div class="row"><span>${text}</span><span class="muted">${value}</span></div>`;

    $('norms').innerHTML = orNone((mind.active_norms ?? []).map(n =>
        row(words(n.rule), `strength ${percent(n.strength)}`)), 'No norm has formed yet.');
    $('rituals').innerHTML = orNone((mind.rituals ?? []).map(r =>
        row(`${words(r.name)}: ${r.steps.map(words).join(', ')}`, `passed on ${r.transmissions} times`)), 'No ritual has formed yet.');

    // Every member carries the alliance, so show each one once.
    const alliances = new Map(state.agents.flatMap(a => a.alliances ?? [])
        .map(alliance => [[...alliance.members].sort().join(), alliance]));
    $('alliances').innerHTML = orNone([...alliances.values()].map(a =>
        row(a.members.map(id => escapeHTML(names[id] ?? id)).join(', '), `trust ${a.trust_pool.toFixed(2)}`)), 'No alliance yet.');
}

// --- Charts ---

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const charts = {};

function lineChart(id, series, yAxis = {}) {
    return new Chart($(id), {
        type: 'line',
        data: {
            labels: history.tick,
            datasets: series.map(([label, key], i) => ({
                label, data: history[key], borderColor: css(`--series-${i + 1}`), backgroundColor: css(`--series-${i + 1}`),
                borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, pointHitRadius: 12,
            })),
        },
        options: {
            responsive: true, maintainAspectRatio: false, animation: false, normalized: true,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: { title: { display: true, text: 'tick', color: css('--text-muted') }, grid: { display: false }, ticks: { color: css('--text-muted'), maxTicksLimit: 10, maxRotation: 0 } },
                y: { beginAtZero: true, grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: css('--text-muted') }, ...yAxis },
            },
            plugins: { legend: { display: series.length > 1, labels: { color: css('--text-main'), boxWidth: 12, boxHeight: 2 } } },
        },
    });
}

function renderCharts() {
    charts.population ??= lineChart('chart-population', [['Living villagers', 'population']], { ticks: { precision: 0, color: css('--text-muted') } });
    charts.needs ??= lineChart('chart-needs', [['Hunger', 'hunger'], ['Energy', 'energy']], { max: 100 });
    charts.food ??= lineChart('chart-food', [['Food', 'food']]);
    charts.stability ??= lineChart('chart-stability', [['Stability', 'stability'], ['Conflicts per tick', 'conflict']]);
    Object.values(charts).forEach(chart => chart.update());
}
