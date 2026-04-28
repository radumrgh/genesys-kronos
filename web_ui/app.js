// app.js

const API_BASE = '/api';

// DOM Elements
const board = document.getElementById('village-board');
const timeDisplay = document.getElementById('time-display');
const tickDisplay = document.getElementById('tick-display');
const btnPlay = document.getElementById('btn-play');
const btnStep = document.getElementById('btn-step');
const btnReset = document.getElementById('btn-reset');
const speedSlider = document.getElementById('speed-slider');
const elScenario = document.getElementById('scenario');
const eventLog = document.getElementById('event-log');
const daynightIcon = document.getElementById('daynight-icon');
const daynightText = document.getElementById('daynight-text');
const popDisplay = document.getElementById('pop-display');

const metStability = document.getElementById('met-stability');
const metSurvival = document.getElementById('met-survival');
const metConflict = document.getElementById('met-conflict');
const metRules = document.getElementById('met-rules');
const metSwitches = document.getElementById('met-switches');
const metNorms = document.getElementById('met-norms');
const metReadiness = document.getElementById('met-readiness');
const metReadinessFill = document.getElementById('met-readiness-fill');

const inspectorContent = document.getElementById('inspector-content');
const collectiveContent = document.getElementById('collective-content');

// State Context
let isPlaying = false;
let currentState = null;
let selectedAgentId = null;
let lastRenderedTick = -1;

const GRID_SIZE = 40;
const CELL_SIZE = 16;
let locationsDrawn = false;

const agentTokens = {};

// WebSocket connection
const socket = io();

socket.on("connect", () => {
    console.log("WebSocket connected");
});

socket.on("state_update", (state) => {
    handleStateUpdate(state);
});

socket.on("federation_update", (data) => {
    const vids = Object.keys(data.villages);
    if (vids.length > 0) {
        // Just render the first village for now, or the aggregate
        const state = data.villages[vids[0]];
        handleStateUpdate(state);
    }
});

socket.on("disconnect", () => {
    console.log("WebSocket disconnected");
    pause();
});

function initBoard() {
    board.style.width = `${GRID_SIZE * CELL_SIZE}px`;
    board.style.height = `${GRID_SIZE * CELL_SIZE}px`;
}

// WebSocket Logic
function requestTick() {
    socket.emit("tick");
}

function requestReset() {
    const scenario = elScenario.value;
    socket.emit("reset", { scenario: scenario });

    eventLog.innerHTML = "";
    lastRenderedTick = -1;

    Object.values(agentTokens).forEach(el => el.remove());
    Object.keys(agentTokens).forEach(k => delete agentTokens[k]);

    locationsDrawn = false;
    Array.from(board.querySelectorAll('.world-cell')).forEach(el => el.remove());
}

// Render Pipeline
function handleStateUpdate(state) {
    if (!state || Object.keys(state).length === 0) return;
    currentState = state;

    // Header
    tickDisplay.innerText = state.tick;
    timeDisplay.innerText = `${String(state.hour_of_day).padStart(2, '0')}:00`;
    
    // Update Population Counter
    const aliveCount = state.agents.filter(a => a.is_alive).length;
    popDisplay.innerText = aliveCount;
    
    if (state.is_night) {
        daynightIcon.className = 'fa-solid fa-moon';
        daynightText.innerText = 'Night Cycle';
        daynightIcon.style.color = 'var(--accent-purple)';
    } else {
        daynightIcon.className = 'fa-solid fa-sun';
        daynightText.innerText = 'Day Cycle';
        daynightIcon.style.color = 'var(--warning)';
    }

    // Map
    if (!locationsDrawn) {
        drawLocations(state.world.locations);
        locationsDrawn = true;
    }
    updateAgents(state.agents);

    // Sidebar & Footer
    renderMetrics(state.metrics);
    renderLog(state.recent_events, state.tick);
    if (state.collective_mind) {
        renderCollectiveMind(state.collective_mind);
    }

    if (selectedAgentId) {
        selectAgent(selectedAgentId);
    }
}

function drawLocations(locs) {
    for (const [key, loc] of Object.entries(locs)) {
        loc.cells.forEach(c => {
            const dx = c.x, dy = c.y;
            if (dx >= 0 && dx < GRID_SIZE && dy >= 0 && dy < GRID_SIZE) {
                let classKey = key;
                if (key.startsWith('house_')) classKey = 'house';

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
        
        let ax = agent.position.x;
        let ay = agent.position.y;
        
        const strategy = agent.controller_type || 'cognitive';
        if (!agentTokens[id]) {
            const token = document.createElement('div');
            token.className = 'agent-token';
            if (selectedAgentId === id) token.classList.add('selected');

            // Strategy badge
            const badge = document.createElement('div');
            badge.className = `agent-strategy-badge strategy-${strategy}`;
            badge.title = `Controller: ${strategy}`;
            token.appendChild(badge);

            // 1. Tooltip (on hover)
            const tooltip = document.createElement('div');
            tooltip.className = 'tooltip';
            tooltip.innerText = `${agent.name} (${strategy})`;
            token.appendChild(tooltip);

            // 2. Persistent Label (always visible)
            const label = document.createElement('div');
            label.className = 'agent-label';
            label.innerText = agent.name;
            token.appendChild(label);

            token.onclick = (e) => {
                e.stopPropagation();
                selectAgent(id);
            };

            token.style.transition = 'none';
            token.style.left = `${ax * CELL_SIZE}px`;
            token.style.top = `${ay * CELL_SIZE}px`;

            setTimeout(() => { token.style.transition = ''; }, 50);

            board.appendChild(token);
            agentTokens[id] = token;
        } else {
            const token = agentTokens[id];
            token.style.left = `${ax * CELL_SIZE}px`;
            token.style.top = `${ay * CELL_SIZE}px`;

            if (selectedAgentId === id) token.classList.add('selected');
            else token.classList.remove('selected');

            if (!agent.is_alive) token.classList.add('dead');
            else token.classList.remove('dead');

            // Update badge class if strategy changed
            const badge = token.querySelector('.agent-strategy-badge');
            if (badge) {
                badge.className = `agent-strategy-badge strategy-${strategy}`;
                badge.title = `Controller: ${strategy}`;
            }
        }
    });

    Object.keys(agentTokens).forEach(id => {
        if (!activeIds.has(id)) {
            agentTokens[id].remove();
            delete agentTokens[id];
        }
    });
}

function renderMetrics(metrics) {
    if (!metrics) return;
    metStability.innerText = metrics.stability_score ? metrics.stability_score.toFixed(2) : '0.00';
    metSurvival.innerText = metrics.survival_rate ? `${(metrics.survival_rate * 100).toFixed(0)}%` : '0%';
    metConflict.innerText = metrics.conflict_rate ? metrics.conflict_rate.toFixed(2) : '0.00';
    metRules.innerText = metrics.direct_experience_rules_created || 0;
    metSwitches.innerText = metrics.strategy_switch_rate ? metrics.strategy_switch_rate.toFixed(2) : '0';
    metNorms.innerText = metrics.norm_crystallization_count || 0;

    const readiness = metrics.proto_agi_readiness || 0;
    metReadiness.innerText = `${(readiness * 100).toFixed(0)}%`;
    metReadinessFill.style.width = `${(readiness * 100).toFixed(0)}%`;
}

function renderLog(events, currentTick) {
    if (!events) return;
    
    events.forEach(ev => {
        if (ev.tick > lastRenderedTick) {
            const el = document.createElement('div');
            el.className = 'log-entry';
            if (ev.emotional_intensity > 0.6) el.classList.add('high-priority');
            el.innerHTML = `<span class="time">[T${String(ev.tick).padStart(3, '0')}]</span> ${ev.summary}`;
            eventLog.prepend(el);
            lastRenderedTick = Math.max(lastRenderedTick, ev.tick);
        }
    });
}

function renderCollectiveMind(cm) {
    if (!cm) return;
    let html = '';

    // Norms
    html += `<div class="collective-section"><h5><i class="fa-solid fa-gavel"></i> Emergent Norms</h5>`;
    if (cm.active_norms && cm.active_norms.length > 0) {
        cm.active_norms.forEach(n => {
            html += `<div class="norm-card"><span>${n.rule}</span><span class="strength">${(n.strength * 100).toFixed(0)}%</span></div>`;
        });
    } else {
        html += `<p style="color:var(--text-muted);font-size:0.8rem;font-style:italic;">No norms crystallized yet.</p>`;
    }
    html += `</div>`;

    // Language Drift
    html += `<div class="collective-section"><h5><i class="fa-solid fa-language"></i> Language Drift (Gen ${cm.language_drift_generation || 0})</h5>`;
    if (cm.language_drifted_tokens && cm.language_drifted_tokens.length > 0) {
        cm.language_drifted_tokens.forEach(t => {
            html += `<span class="drift-pill">${t}</span>`;
        });
    } else {
        html += `<p style="color:var(--text-muted);font-size:0.8rem;font-style:italic;">No drift detected.</p>`;
    }
    html += `</div>`;

    // Rituals
    html += `<div class="collective-section"><h5><i class="fa-solid fa-hands-praying"></i> Rituals</h5>`;
    if (cm.rituals && cm.rituals.length > 0) {
        cm.rituals.forEach(r => {
            html += `<div class="ritual-card"><strong>${r.name}</strong> <span style="color:var(--text-muted);font-size:0.7rem;">(${r.transmissions} transmissions)</span><div class="steps">${r.steps.join(' → ')}</div></div>`;
        });
    } else {
        html += `<p style="color:var(--text-muted);font-size:0.8rem;font-style:italic;">No rituals established.</p>`;
    }
    html += `</div>`;

    // Redstone Projects
    html += `<div class="collective-section"><h5><i class="fa-solid fa-microchip"></i> Redstone Projects</h5>`;
    if (cm.redstone_projects && cm.redstone_projects.length > 0) {
        cm.redstone_projects.forEach(p => {
            html += `<div class="project-card"><span>${p.project_id}</span><span class="status">${p.status}</span></div>`;
        });
    } else {
        html += `<p style="color:var(--text-muted);font-size:0.8rem;font-style:italic;">No active projects.</p>`;
    }
    html += `</div>`;

    collectiveContent.innerHTML = html;
}

function getProgressColor(val, inverse = false) {
    if (inverse) {
        if (val > 0.7) return 'danger';
        if (val > 0.4) return 'warning';
        return 'success';
    } else {
        if (val < 0.3) return 'danger';
        if (val < 0.6) return 'warning';
        return 'success';
    }
}

function selectAgent(id) {
    selectedAgentId = id;
    
    Object.keys(agentTokens).forEach(tid => {
        if (tid === id) agentTokens[tid].classList.add('selected');
        else agentTokens[tid].classList.remove('selected');
    });

    if (!currentState) return;
    const agent = currentState.agents.find(a => a.agent_id === id);
    if (!agent) {
        selectedAgentId = null;
        inspectorContent.innerHTML = `
            <div class="empty-state">
                <div class="scan-animation"></div>
                <i class="fa-solid fa-crosshairs"></i>
                <p>Target lost. Select new entity.</p>
            </div>`;
        return;
    }

    let html = `
        <div class="agent-header">
            <div class="agent-avatar">${agent.name.charAt(0)}</div>
            <div class="agent-info">
                <h3>${agent.name}</h3>
                <span class="role">${agent.role || 'Balanced'}</span>
            </div>
        </div>
        
        <div class="data-section">
            <div style="display:flex; justify-content:space-between; margin-bottom:8px; font-size:0.85rem;">
                <span style="color:var(--text-muted)">Current Objective:</span>
                <span class="accent-text">${agent.goal}</span>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:8px; font-size:0.85rem;">
                <span style="color:var(--text-muted)">Lifespan:</span>
                <span class="mono-data">${agent.age} / ${agent.max_age}</span>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:8px; font-size:0.85rem;">
                <span style="color:var(--text-muted)">Status:</span>
                <strong style="color: ${agent.is_alive ? 'var(--success)' : 'var(--danger)'}">${agent.is_alive ? 'ONLINE' : 'TERMINATED'}</strong>
            </div>
        </div>

        <div class="data-section">
            <h4><i class="fa-solid fa-heart-pulse"></i> Vitals</h4>
            
            <div style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; font-size:0.75rem;"><span>Health</span><span class="mono-data">${(agent.health*100).toFixed(0)}%</span></div>
                <div class="progress-track"><div class="progress-fill ${getProgressColor(agent.health)}" style="width: ${(agent.health*100).toFixed(0)}%"></div></div>
            </div>
            <div style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; font-size:0.75rem;"><span>Energy</span><span class="mono-data">${(agent.energy*100).toFixed(0)}%</span></div>
                <div class="progress-track"><div class="progress-fill ${getProgressColor(agent.energy)}" style="width: ${(agent.energy*100).toFixed(0)}%"></div></div>
            </div>
        </div>
        
        <div class="status-grid">
            <div class="status-box">
                <span class="label">Hunger</span>
                <span class="value mono-data" style="color: ${agent.hunger > 0.7 ? 'var(--danger)' : '#fff'}">${agent.hunger.toFixed(2)}</span>
            </div>
            <div class="status-box">
                <span class="label">Fatigue</span>
                <span class="value mono-data" style="color: ${agent.fatigue > 0.7 ? 'var(--warning)' : '#fff'}">${agent.fatigue.toFixed(2)}</span>
            </div>
        </div>

        <div class="data-section">
            <h4><i class="fa-solid fa-cube"></i> Resources</h4>
            <div class="inventory-pills">
                <div class="inv-pill"><i class="fa-solid fa-wheat-awn"></i> ${agent.inventory?.food || 0}</div>
                <div class="inv-pill"><i class="fa-solid fa-tree"></i> ${agent.inventory?.wood || 0}</div>
            </div>
        </div>

        <div class="data-section">
            <h4><i class="fa-solid fa-network-wired"></i> Neural Core</h4>
            <div class="belief-list">
    `;

    const topBeliefs = agent.beliefs.slice(0, 3);
    if (topBeliefs.length === 0) {
        html += `<p style="color: var(--text-muted); font-style: italic; font-size:0.8rem;">No active patterns detected.</p>`;
    } else {
        topBeliefs.forEach(b => {
            html += `
            <div class="belief-card">
                <span class="conf">${(b.confidence * 100).toFixed(0)}%</span>
                <span style="color:var(--accent-blue)">${b.subject}</span> ${b.predicate} <span style="color:var(--accent-purple)">${b.object}</span>
            </div>`;
        });
    }

    html += `</div></div>`;

    // Phase 20: Metacognitive Status
    if (agent.metacognitive_status) {
        const ms = agent.metacognitive_status;
        html += `
        <div class="data-section">
            <h4><i class="fa-solid fa-brain"></i> Metacognition</h4>
            <div style="display:flex; justify-content:space-between; margin-bottom:8px; font-size:0.85rem;">
                <span style="color:var(--text-muted)">Strategy:</span>
                <span class="accent-text">${ms.current_strategy}</span>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:8px; font-size:0.85rem;">
                <span style="color:var(--text-muted)">Calibrated:</span>
                <span style="color:${ms.is_well_calibrated ? 'var(--success)' : 'var(--warning)'};">${ms.is_well_calibrated ? 'YES' : 'NO'}</span>
            </div>
        </div>`;
    }

    // Phase 18: Redstone Patterns
    if (agent.redstone_patterns && agent.redstone_patterns.length > 0) {
        html += `
        <div class="data-section">
            <h4><i class="fa-solid fa-microchip"></i> Redstone Patterns</h4>
            <div class="belief-list">`;
        agent.redstone_patterns.forEach(p => {
            html += `
            <div class="belief-card">
                <span class="conf">${(p.confidence * 100).toFixed(0)}%</span>
                <span style="color:var(--accent-cyan)">${p.pattern_id}</span> <span style="color:var(--text-muted);font-size:0.75rem;">observed ${p.observed_count}x</span>
            </div>`;
        });
        html += `</div></div>`;
    }

    inspectorContent.innerHTML = html;
}

// Controls (WebSocket streaming)
function play() {
    isPlaying = true;
    btnPlay.innerHTML = '<i class="fa-solid fa-pause"></i> <span>Pause</span>';
    btnPlay.classList.remove('btn-primary');
    btnPlay.classList.add('btn-secondary');
    btnPlay.style.color = 'var(--warning)';
    btnPlay.style.border = '1px solid var(--warning)';

    // Tell server to start auto-ticking via WebSocket (interval based on slider)
    const interval = speedSlider ? parseInt(speedSlider.value) : 200;
    socket.emit("auto_tick", { enabled: true, interval: interval });
}

function pause() {
    isPlaying = false;
    btnPlay.innerHTML = '<i class="fa-solid fa-play"></i> <span>Run Engine</span>';
    btnPlay.classList.add('btn-primary');
    btnPlay.classList.remove('btn-secondary');
    btnPlay.style.color = '';
    btnPlay.style.border = '';

    // Tell server to stop auto-ticking
    socket.emit("auto_tick", { enabled: false });
}

btnPlay.addEventListener('click', () => {
    if (isPlaying) pause();
    else play();
});

btnStep.addEventListener('click', () => {
    if (isPlaying) pause();
    requestTick();
});

btnReset.addEventListener('click', () => {
    if (isPlaying) pause();
    requestReset();
});

elScenario.addEventListener('change', () => {
    if (isPlaying) pause();
    requestReset();
});

if (speedSlider) {
    speedSlider.addEventListener('change', (e) => {
        if (isPlaying) {
            socket.emit("auto_tick", { enabled: true, interval: parseInt(e.target.value) });
        }
    });
}

// Init — WebSocket will push initial state on connect
initBoard();
