from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from flask_socketio import SocketIO, emit
from dataclasses import replace

from village_sim.sdk import Simulation, ConfigBuilder
from village_sim.simulation import build_snapshot
from village_sim.simulation.scenarios import apply_scenario_config

app = Flask(__name__, static_folder="web_ui")
# Allow CORS for local development
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Global simulation state managed through the stable SDK
_sdk_sim = None
_current_config = None
_auto_tick_thread = None
_auto_tick_running = False


def get_simulation(reset=False, scenario="baseline"):
    global _sdk_sim, _current_config
    if _sdk_sim is None or reset:
        base_config = (
            ConfigBuilder().database("data/village_ui.db").seed(7).agents(8).build()
        )
        _current_config = apply_scenario_config(base_config, scenario)
        _sdk_sim = Simulation.create(config=_current_config, reset=True)
    return _sdk_sim


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/<path:path>")
def static_proxy(path):
    return send_from_directory(app.static_folder, path)


@app.route("/api/state", methods=["GET"])
def get_state():
    sim = get_simulation()
    return jsonify(build_snapshot(sim._engine))


@app.route("/api/tick", methods=["POST"])
def do_tick():
    sim = get_simulation()
    sim.step()
    snapshot = build_snapshot(sim._engine)
    socketio.emit("state_update", snapshot)
    return jsonify(snapshot)


@app.route("/api/reset", methods=["POST"])
def do_reset():
    scenario = request.args.get("scenario", "baseline")
    sim = get_simulation(reset=True, scenario=scenario)
    snapshot = build_snapshot(sim._engine)
    socketio.emit("state_update", snapshot)
    return jsonify(snapshot)


# ---------------------------------------------------------------------------
# WebSocket events
# ---------------------------------------------------------------------------


@socketio.on("connect")
def handle_connect():
    sim = get_simulation()
    emit("state_update", build_snapshot(sim._engine))


@socketio.on("tick")
def handle_ws_tick():
    sim = get_simulation()
    sim.step()
    socketio.emit("state_update", build_snapshot(sim._engine))


@socketio.on("reset")
def handle_ws_reset(data):
    scenario = data.get("scenario", "baseline") if data else "baseline"
    sim = get_simulation(reset=True, scenario=scenario)
    socketio.emit("state_update", build_snapshot(sim._engine))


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
                sim = get_simulation()
                sim.step()
                socketio.emit("state_update", build_snapshot(sim._engine))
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
