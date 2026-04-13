import argparse
import json
import logging
import os
import webbrowser
from dataclasses import replace
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from village_sim.config import SimulationConfig
from village_sim.simulation import SimulationEngine, build_snapshot
from village_sim.simulation.scenarios import apply_scenario_config

# Global state
engine = None
base_config = None

class SimulationAPIHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith('/api/'):
            self.handle_api(path, parsed.query)
            return

        # Redirect root to web_ui/index.html
        if path == '/':
            self.path = '/web_ui/index.html'
        elif not path.startswith('/web_ui/'):
            self.path = '/web_ui' + path

        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith('/api/'):
            self.handle_api(path, parsed.query, method='POST')
            return

        self.send_error(404, "Not Found")

    def handle_api(self, path, query_string, method='GET'):
        global engine, base_config
        query = parse_qs(query_string)

        try:
            if path == '/api/state':
                self.send_json(self._get_state())

            elif path == '/api/tick' and method == 'POST':
                ticks = int(query.get('ticks', ['1'])[0])
                engine.run(ticks)
                self.send_json(self._get_state())

            elif path == '/api/reset' and method == 'POST':
                scenario_key = query.get('scenario', ['baseline'])[0]
                config = apply_scenario_config(base_config, scenario_key)
                if engine is not None:
                    engine.close()
                new_engine = SimulationEngine(config=config, reset=True)
                engine = new_engine
                self.send_json(self._get_state())
                
            else:
                self.send_error(404, "API Endpoint Not Found")

        except Exception as e:
            logging.error(f"API Error: {e}", exc_info=True)
            self.send_error(500, str(e))

    def _get_state(self):
        global engine
        if engine is None:
            return {}
        return build_snapshot(engine)

    def send_json(self, data):
        data_str = json.dumps(data)
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data_str)))
        self.end_headers()
        self.wfile.write(data_str.encode('utf-8'))

    # Disable logging to console for static files if requested
    def log_message(self, format, *args):
        if not self.path.startswith('/api/'):
            return
        super().log_message(format, *args)


def main():
    global engine, base_config
    parser = argparse.ArgumentParser(description="Live Web UI for Genesys World")
    parser.add_argument("--port", type=int, default=8000, help="Web server port")
    parser.add_argument("--db", type=Path, default=Path("data/live_village.db"), help="SQLite database path")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--agents", type=int, default=15, help="Number of starting agents")
    parser.add_argument("--scenario", type=str, default="baseline", help="Scenario alias to start with")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    base_config = replace(
        SimulationConfig(),
        database_path=args.db,
        seed=args.seed,
        starting_agents=args.agents,
    )

    # Initialize the engine
    logging.info("Initializing SimulationEngine...")
    config = apply_scenario_config(base_config, args.scenario)
    engine = SimulationEngine(config=config, reset=True)

    # Make sure web_ui folder exists
    os.makedirs("web_ui", exist_ok=True)

    # Start server
    server_address = ('', args.port)
    httpd = HTTPServer(server_address, SimulationAPIHandler)
    logging.info(f"Serving HTTP on port {args.port} (http://localhost:{args.port}/) ...")
    
    # Auto-open browser
    webbrowser.open_new_tab(f'http://localhost:{args.port}/')

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if engine is not None:
            engine.close()
        logging.info("Server stopped.")

if __name__ == '__main__':
    main()
