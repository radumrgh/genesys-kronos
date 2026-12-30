// Genesys Kronos — Village Monitor App
const API_BASE = '/api';

// --- DOM Elements ---
const board = document.getElementById('village-board');
const timeDisplay = document.getElementById('time-display');
const tickDisplay = document.getElementById('tick-display');
const popDisplay = document.getElementById('pop-display');
const btnPlay = document.getElementById('btn-play');
const btnStep = document.getElementById('btn-step');
const btnReset = document.getElementById('btn-reset');
const elScenario = document.getElementById('scenario');
const eventLog = document.getElementById('event-log');
const daynightIcon = document.getElementById('daynight-icon');
const daynightText = document.getElementById('daynight-text');

// Metrics
const metStability = document.getElementById('met-stability');
const metSurvival = document.getElementById('met-survival');
const metConflict = document.getElementById('met-conflict');
const metVolatility = document.getElementById('met-volatility');
const metChecks = document.getElementById('met-checks');
const metChecksFill = document.getElementById('met-checks-fill');

// Tab Navigation
const navBtns = document.querySelectorAll('.nav-btn');
const tabContents = document.querySelectorAll('.tab-content');

// --- Global State ---
let isPlaying = false;
let currentState = null;
let selectedAgentId = null;
let lastRenderedTick = -1;
const GRID_SIZE = 40;
const CELL_SIZE = 16;
let locationsDrawn = false;
const agentTokens = {};

// History for Analytics
const MAX_HISTORY = 50;
const history = {
    ticks: [],
    population: [],
    wellbeing: [],
    avgEnergy: [],
    avgHunger: [],
    conflict: [],
    stability: []
};

function escapeHTML(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

// --- Chart Instances ---
let popChart, vitalsChart, evolutionChart, stabilityChart;

// --- Initialization ---
// Initialize Socket.IO with polling first for maximum compatibility
const socket = io({
    transports: ['polling', 'websocket'],
    reconnectionAttempts: 5,
    timeout: 10000
});

socket.on("connect", () => console.log("System Link Established"));
socket.on("state_update", handleStateUpdate);
socket.on("federation_update", (data) => {
    const vids = Object.keys(data.villages);
    if (vids.length > 0) handleStateUpdate(data.villages[vids[0]]);
});
socket.on("disconnect", () => {
    console.warn("System Link Severed");
    pause();
});

function init() {
    initBoard();
    initTabs();
    initCharts();
}

function initBoard() {
    board.style.width = `${GRID_SIZE * CELL_SIZE}px`;
    board.style.height = `${GRID_SIZE * CELL_SIZE}px`;
}

function initTabs() {
    navBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.getAttribute('data-tab');
            
            navBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            tabContents.forEach(tab => {
                tab.classList.remove('active');
                if (tab.id === `tab-${tabId}`) tab.classList.add('active');
            });

            if (tabId === 'analytics') updateCharts();
        });
    });
}

function initCharts() {
    const commonOptions = {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
            y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#64748B' } },
            x: { grid: { display: false }, ticks: { color: '#64748B' } }
        },
        plugins: { legend: { labels: { color: '#F1F5F9', font: { family: 'Inter' } } } },
        animation: false
    };

    const ctxPop = document.getElementById('population-chart').getContext('2d');
    popChart = new Chart(ctxPop, {
        type: 'line',
        data: { labels: [], datasets: [{ label: 'Population', data: [], borderColor: '#00F0FF', backgroundColor: 'rgba(0, 240, 255, 0.1)', fill: true, tension: 0.4 }] },
        options: commonOptions
    });

    const ctxVitals = document.getElementById('vitals-chart').getContext('2d');
    vitalsChart = new Chart(ctxVitals, {
        type: 'line',
        data: { labels: [], datasets: [
            { label: 'Avg Energy', data: [], borderColor: '#38BDF8', tension: 0.4 },
            { label: 'Avg Hunger', data: [], borderColor: '#FB923C', tension: 0.4 }
        ]},
        options: commonOptions
    });

    const ctxEvolution = document.getElementById('evolution-chart').getContext('2d');
    evolutionChart = new Chart(ctxEvolution, {
        type: 'line',
        data: { labels: [], datasets: [{ label: 'Wellbeing % (average so far)', data: [], borderColor: '#10B981', tension: 0.4 }] },
        options: commonOptions
    });

    const ctxStability = document.getElementById('stability-chart').getContext('2d');
    stabilityChart = new Chart(ctxStability, {
        type: 'line',
        data: { labels: [], datasets: [
            { label: 'Stability', data: [], borderColor: '#8B5CF6', tension: 0.4 },
            { label: 'Conflict', data: [], borderColor: '#EF4444', tension: 0.4 }
        ]},
        options: commonOptions
    });
}

// --- Render Core ---
function handleStateUpdate(state) {
    if (!state) return;
    currentState = state;

    // Global Header & Metrics
    tickDisplay.innerText = state.tick;
    timeDisplay.innerText = `${String(state.hour_of_day).padStart(2, '0')}:00`;
    
    const aliveAgents = state.agents.filter(a => a.is_alive);
    popDisplay.innerText = aliveAgents.length;
    
    if (state.is_night) {
        daynightIcon.className = 'fa-solid fa-moon';
        daynightText.innerText = 'Night Cycle';
        daynightIcon.style.color = 'var(--accent-purple)';
    } else {
        daynightIcon.className = 'fa-solid fa-sun';
        daynightText.innerText = 'Day Cycle';
        daynightIcon.style.color = 'var(--warning)';
    }

    renderMetrics(state.metrics);
    renderLog(state.recent_events, state.tick);

    // Map Update
    if (!locationsDrawn) {
        drawLocations(state.world.locations);
        locationsDrawn = true;
    }
    updateAgents(state.agents);

    // Push to History
    updateHistory(state, aliveAgents);

    // Dynamic Tab Data
    const activeTab = document.querySelector('.nav-btn.active').getAttribute('data-tab');
    if (activeTab === 'population') renderPopulationTable(state.agents);
    if (activeTab === 'culture') renderCulture(state);
    if (activeTab === 'analytics') updateCharts();

    // Inspector Update
    if (selectedAgentId) renderInspector(selectedAgentId);
}

function updateHistory(state, aliveAgents) {
    if (state.tick === lastRenderedTick) return;
    
    history.ticks.push(state.tick);
    history.population.push(aliveAgents.length);
    history.wellbeing.push((state.metrics.wellbeing || 0) * 100);
    
    const avgEnergy = aliveAgents.reduce((sum, a) => sum + a.energy, 0) / (aliveAgents.length || 1);
    const avgHunger = aliveAgents.reduce((sum, a) => sum + a.hunger, 0) / (aliveAgents.length || 1);
    history.avgEnergy.push(avgEnergy * 100);
    history.avgHunger.push(avgHunger * 100);
    
    history.conflict.push(state.metrics.conflict_rate || 0);
    history.stability.push(state.metrics.stability_score || 0);

    if (history.ticks.length > MAX_HISTORY) {
        Object.keys(history).forEach(key => history[key].shift());
    }
}

function drawLocations(locs) {
    board.querySelectorAll('.world-cell').forEach(el => el.remove());
    for (const [key, loc] of Object.entries(locs)) {
        loc.cells.forEach(c => {
            const dx = c.x, dy = c.y;
            if (dx >= 0 && dx < GRID_SIZE && dy >= 0 && dy < GRID_SIZE) {
                let classKey = key.startsWith('house_') ? 'house' : key;
                const cell = document.createElement('div');
                cell.className = `world-cell ${classKey}`;
                cell.style.left = `${dx * CELL_SIZE}px`;
                cell.style.top = `${dy * CELL_SIZE}px`;
                board.appendChild(cell);
            }
        });
    }
}

function updateAgents(agents) {
    const activeIds = new Set();
    agents.forEach(agent => {
        const id = agent.agent_id;
        activeIds.add(id);
        
        let token = agentTokens[id];
        if (!token) {
            token = document.createElement('div');
            token.className = 'agent-token';
            token.innerHTML = `<div class="agent-label">${escapeHTML(agent.name)}</div>`;
            token.onclick = (e) => { e.stopPropagation(); selectAgent(id); };
            board.appendChild(token);
            agentTokens[id] = token;
        }

        token.style.left = `${agent.position.x * CELL_SIZE}px`;
        token.style.top = `${agent.position.y * CELL_SIZE}px`;
        token.classList.toggle('selected', selectedAgentId === id);
        token.classList.toggle('dead', !agent.is_alive);
    });

    Object.keys(agentTokens).forEach(id => {
        if (!activeIds.has(id)) {
            agentTokens[id].remove();
            delete agentTokens[id];
        }
    });
}

function renderMetrics(metrics) {
    metStability.innerText = metrics.stability_score ? metrics.stability_score.toFixed(2) : '0.00';
    metSurvival.innerText = metrics.survival_rate ? `${(metrics.survival_rate * 100).toFixed(0)}%` : '0%';
    metConflict.innerText = metrics.conflict_rate ? metrics.conflict_rate.toFixed(2) : '0.00';
    metVolatility.innerText = metrics.cultural_volatility ? metrics.cultural_volatility.toFixed(2) : '0.00';

    const passed = metrics.behaviour_checks_passed || 0;
    const total = metrics.behaviour_checks_total || 0;
    metChecks.innerText = `${passed}/${total}`;
    metChecksFill.style.width = `${total ? (passed / total * 100).toFixed(0) : 0}%`;
}

function renderLog(events, currentTick) {
    if (!events) return;
    events.forEach(ev => {
        if (ev.tick > lastRenderedTick) {
            const el = document.createElement('div');
            el.className = `log-entry ${ev.emotional_intensity > 0.7 ? 'high-priority' : ''}`;
            el.innerHTML = `<span class="time mono-data">[T${String(ev.tick).padStart(3, '0')}]</span> ${escapeHTML(ev.summary)}`;
            eventLog.prepend(el);
            lastRenderedTick = Math.max(lastRenderedTick, ev.tick);
        }
    });
}

// --- Tab: Population ---
function renderPopulationTable(agents) {
    const body = document.getElementById('population-body');
    body.innerHTML = agents.map(a => `
        <tr onclick="selectAgent('${a.agent_id}')" style="cursor:pointer">
            <td><strong class="text-cyan">${escapeHTML(a.name)}</strong></td>
            <td><span class="role-badge">${escapeHTML(a.role)}</span></td>
            <td><span class="${a.is_alive ? 'text-success' : 'text-danger'}">${a.is_alive ? 'ALIVE' : 'DEAD'}</span></td>
            <td>${(a.health*100).toFixed(0)}%</td>
            <td>${(a.energy*100).toFixed(0)}%</td>
            <td>${a.hunger.toFixed(2)}</td>
            <td>${a.age}</td>
            <td class="text-pink">${escapeHTML(a.ambition || 'None')}</td>
            <td><button class="btn-secondary" style="width:30px;height:30px"><i class="fa-solid fa-eye"></i></button></td>
        </tr>
    `).join('');
}

// --- Tab: Culture ---
function renderCulture(state) {
    const cm = state.collective_mind;
    
    // Myth
    document.getElementById('myth-content').innerHTML = `
        <div class="data-section">
            <h1 class="text-cyan" style="font-size: 2rem; margin-bottom: 10px;">${escapeHTML(cm.active_myth || 'No Legend Active')}</h1>
            <p class="text-muted">Current Mythological Cycle: <span class="mono-data">${cm.myth_cycles || 0}</span></p>
        </div>
        <div class="data-section">
            <h4>Cultural Volatility</h4>
            <div class="vital-bar"><div class="vital-fill" style="width:${(cm.cultural_volatility*100)}%; background: var(--accent-pink)"></div></div>
        </div>
    `;

    // Norms
    document.getElementById('norms-content').innerHTML = cm.active_norms.length ? cm.active_norms.map(n => `
        <div class="norm-card" style="border-left-color: var(--success)">
            <span>${escapeHTML(n.rule)}</span>
            <span class="mono-data text-success">${(n.strength*100).toFixed(0)}%</span>
        </div>
    `).join('') : '<p class="text-muted italic">No social contracts crystallized.</p>';

    // Rituals
    document.getElementById('rituals-content').innerHTML = cm.rituals.length ? cm.rituals.map(r => `
        <div class="ritual-card" style="border-left-color: var(--accent-purple)">
            <strong>${escapeHTML(r.name)}</strong>
            <div class="steps" style="color: var(--accent-blue)">${r.steps.map(s => escapeHTML(s)).join(' → ')}</div>
            <div style="font-size: 0.7rem; margin-top: 5px">Shared ${r.transmissions} times</div>
        </div>
    `).join('') : '<p class="text-muted italic">No shared rituals discovered.</p>';

    // Redstone
    document.getElementById('redstone-content').innerHTML = cm.redstone_projects.length ? cm.redstone_projects.map(p => `
        <div class="project-card" style="border-left-color: var(--accent-cyan)">
            <span>${escapeHTML(p.project_id)} (using ${escapeHTML(p.pattern_id)})</span>
            <span class="status">${escapeHTML(p.status)}</span>
        </div>
    `).join('') : '<p class="text-muted italic">No engineering projects active.</p>';
}

// --- Tab: Analytics ---
function updateCharts() {
    if (!popChart) return;
    
    popChart.data.labels = history.ticks;
    popChart.data.datasets[0].data = history.population;
    popChart.update();

    vitalsChart.data.labels = history.ticks;
    vitalsChart.data.datasets[0].data = history.avgEnergy;
    vitalsChart.data.datasets[1].data = history.avgHunger;
    vitalsChart.update();

    evolutionChart.data.labels = history.ticks;
    evolutionChart.data.datasets[0].data = history.wellbeing;
    evolutionChart.update();

    stabilityChart.data.labels = history.ticks;
    stabilityChart.data.datasets[0].data = history.stability;
    stabilityChart.data.datasets[1].data = history.conflict;
    stabilityChart.update();
}

// --- Agent Selection & Inspector ---
function selectAgent(id) {
    selectedAgentId = id;
    document.getElementById('selected-agent-id').innerText = id.split('_')[1] || id;
    updateAgents(currentState ? currentState.agents : []);
    renderInspector(id);
}

function renderInspector(id) {
    const agent = currentState.agents.find(a => a.agent_id === id);
    if (!agent) return;

    const getProgressColor = (val) => val > 0.7 ? 'var(--success)' : val > 0.4 ? 'var(--warning)' : 'var(--danger)';
    
    let html = `
        <div class="agent-header">
            <div class="agent-avatar">${escapeHTML(agent.name.charAt(0))}</div>
            <div class="agent-info">
                <h3>${escapeHTML(agent.name)}</h3>
                <span class="role">${escapeHTML(agent.role)}</span>
            </div>
        </div>

        <div class="data-section">
            <div class="identity-badge">${escapeHTML(agent.narrative_identity?.dominant_trait || 'Survivor')}</div>
            <p style="font-size:0.8rem; color:var(--text-muted); margin-top:10px">Ego Strength: <span class="text-cyan">${(agent.narrative_identity?.ego_strength*100 || 0).toFixed(0)}%</span></p>
            ${agent.narrative_identity?.is_in_crisis ? '<p class="text-danger" style="font-weight:700">EXISTENTIAL CRISIS DETECTED</p>' : ''}
        </div>

        <div class="vitals-grid">
            <div class="vital-card">
                <div class="vital-label"><span>Health</span><span>${(agent.health*100).toFixed(0)}%</span></div>
                <div class="vital-bar"><div class="vital-fill" style="width:${agent.health*100}%; background:${getProgressColor(agent.health)}"></div></div>
            </div>
            <div class="vital-card">
                <div class="vital-label"><span>Energy</span><span>${(agent.energy*100).toFixed(0)}%</span></div>
                <div class="vital-bar"><div class="vital-fill" style="width:${agent.energy*100}%; background:${getProgressColor(agent.energy)}"></div></div>
            </div>
        </div>

        <div class="data-section">
            <h4>Current Objective</h4>
            <div class="accent-text" style="font-size:1rem">${escapeHTML(agent.goal)}</div>
        </div>

        <div class="data-section">
            <h4>Emotions</h4>
            <div class="emotion-cluster">
                ${Object.entries(agent.emotions || {}).map(([emo, val]) => `
                    <div class="emotion-pill ${val > 0.5 ? 'active' : ''}">${escapeHTML(emo)} ${(val*100).toFixed(0)}%</div>
                `).join('')}
            </div>
        </div>

        <div class="data-section">
            <h4>Resources</h4>
            <div class="inventory-pills">
                ${Object.entries(agent.inventory || {}).map(([res, val]) => `
                    <div class="inv-pill"><i class="fa-solid ${getIcon(res)}"></i> ${val}</div>
                `).join('')}
            </div>
        </div>

        <div class="data-section">
            <h4>Social Alliances</h4>
            ${agent.alliances?.length ? agent.alliances.map(a => `
                <div class="norm-card" style="border-left-color: var(--accent-cyan)">
                    <span>Alliance (${a.members.length})</span>
                    <span class="mono-data">${(a.trust_pool*100).toFixed(0)}%</span>
                </div>
            `).join('') : '<p class="text-muted italic" style="font-size:0.8rem">Individualist / No Alliances</p>'}
        </div>
    `;

    document.getElementById('inspector-content').innerHTML = html;
}

function getIcon(res) {
    const icons = { food: 'fa-wheat-awn', wood: 'fa-tree', coins: 'fa-coins', stone: 'fa-cube', herb: 'fa-leaf' };
    return icons[res] || 'fa-box';
}

// --- Control Handlers ---
function play() {
    isPlaying = true;
    btnPlay.innerHTML = '<i class="fa-solid fa-pause"></i> <span>Pause</span>';
    btnPlay.classList.replace('btn-primary', 'btn-secondary');
    socket.emit("auto_tick", { enabled: true, interval: 200 });
}

function pause() {
    isPlaying = false;
    btnPlay.innerHTML = '<i class="fa-solid fa-play"></i> <span>Run Engine</span>';
    btnPlay.classList.replace('btn-secondary', 'btn-primary');
    socket.emit("auto_tick", { enabled: false });
}

btnPlay.onclick = () => isPlaying ? pause() : play();
btnStep.onclick = () => { pause(); socket.emit("tick"); };
btnReset.onclick = () => { pause(); socket.emit("reset", { scenario: elScenario.value }); history.ticks=[]; /* Clear other history too */ };

// Start
init();
