from __future__ import annotations

import logging
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from dataclasses import replace

from village_sim.config import SimulationConfig
from village_sim.simulation import SimulationEngine, build_snapshot
from village_sim.simulation.scenarios import apply_scenario_config

app = Flask(__name__, static_folder="web_ui")

# Global simulation state
engine = None
current_config = None

def get_engine(reset=False, scenario="baseline"):
    global engine, current_config
    if engine is None or reset:
        base_config = SimulationConfig(
            database_path=Path("data/village_ui.db"),
            seed=7,
            starting_agents=8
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
    return jsonify(build_snapshot(sim))

@app.route("/api/reset", methods=["POST"])
def do_reset():
    scenario = request.args.get("scenario", "baseline")
    sim = get_engine(reset=True, scenario=scenario)
    return jsonify(build_snapshot(sim))

if __name__ == "__main__":
    # Ensure data directory exists
    Path("data").mkdir(exist_ok=True)
    
    print("\n" + "="*50)
    print(" GENESYS WORLD - WEB API BRIDGE")
    print("="*50)
    print(" Running at: http://127.0.0.1:5000")
    print(" Serving UI: web_ui/")
    print("="*50 + "\n")
    
    # Disable excessive logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    
    # threaded=False is critical because the SimulationEngine/SQLite 
    # connection is held globally and SQLite objects cannot be shared between threads by default.
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)
