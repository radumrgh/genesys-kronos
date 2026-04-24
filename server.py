from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from flask_socketio import SocketIO, emit
from dataclasses import replace

from village_sim.config import SimulationConfig
from village_sim.simulation import SimulationEngine, build_snapshot
from village_sim.simulation.scenarios import apply_scenario_config

app = Flask(__name__, static_folder="web_ui")
# Allow CORS for local development
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Global simulation state
engine = None
current_config = None
_auto_tick_thread = None
_auto_tick_running = False


def get_engine(reset=False, scenario="baseline"):
    global engine, current_config
    if engine is None or reset:
        base_config = SimulationConfig(
            database_path=Path("data/village_ui.db"), seed=7, starting_agents=8
        )
        current_config = apply_scenario_config(base_config, scenario)
        engine = SimulationEngine(config=current_config, reset=True)
    return engine


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/<path:path>")
def static_proxy(path):
    return send_from_directory(app.static_folder, path)


@app.route("/api/state", methods=["GET"])
def get_state():
    sim = get_engine()
    return jsonify(build_snapshot(sim))


@app.route("/api/tick", methods=["POST"])
def do_tick():
    sim = get_engine()
    sim.step()
    snapshot = build_snapshot(sim)
    socketio.emit("state_update", snapshot)
    return jsonify(snapshot)


@app.route("/api/reset", methods=["POST"])
def do_reset():
    scenario = request.args.get("scenario", "baseline")
    sim = get_engine(reset=True, scenario=scenario)
    snapshot = build_snapshot(sim)
    socketio.emit("state_update", snapshot)
    return jsonify(snapshot)


# ---------------------------------------------------------------------------
# WebSocket events
# ---------------------------------------------------------------------------


@socketio.on("connect")
def handle_connect():
    sim = get_engine()
    emit("state_update", build_snapshot(sim))


@socketio.on("tick")
def handle_ws_tick():
    sim = get_engine()
    sim.step()
    socketio.emit("state_update", build_snapshot(sim))


@socketio.on("reset")
def handle_ws_reset(data):
    scenario = data.get("scenario", "baseline") if data else "baseline"
    sim = get_engine(reset=True, scenario=scenario)
    socketio.emit("state_update", build_snapshot(sim))


@socketio.on("auto_tick")
def handle_auto_tick(data):
    global _auto_tick_running, _auto_tick_thread
    enabled = data.get("enabled", False) if data else False
    interval = data.get("interval", 200) if data else 200  # ms

    if enabled and not _auto_tick_running:
        _auto_tick_running = True

        def _loop():
            global _auto_tick_running
            while _auto_tick_running:
                sim = get_engine()
                sim.step()
                socketio.emit("state_update", build_snapshot(sim))
                socketio.sleep(interval / 1000.0)

        _auto_tick_thread = socketio.start_background_task(_loop)
    elif not enabled:
        _auto_tick_running = False


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)

    print("\n" + "=" * 50)
    print(" GENESYS WORLD - WEB API + WEBSOCKET")
    print("=" * 50)
    print(" HTTP API:  http://127.0.0.1:5000")
    print(" WebSocket: ws://127.0.0.1:5000")
    print(" Serving UI: web_ui/")
    print("=" * 50 + "\n")

    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)

    socketio.run(app, host="127.0.0.1", port=5000, debug=False)
