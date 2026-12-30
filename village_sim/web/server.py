"""Web server for one shared village.

Every browser tab and HTTP client sees and controls the same simulation.  The
engine is not thread-safe while Flask answers each request in its own thread,
so all access goes through ``Village``, which holds a single lock.

There is no login.  By default the server only answers this computer, and pages
from other sites cannot use it: requests have to name this server as their host,
so a site that points its own name at this computer is refused too.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import secrets
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from flask import Flask, Response, jsonify, request
from flask_socketio import SocketIO, emit

from village_sim.memory import VillageInUse
from village_sim.sdk import ConfigBuilder, Simulation
from village_sim.simulation.scenarios import (
    SCENARIOS,
    ScenarioResolutionError,
    scenario_to_run,
)

logger = logging.getLogger("genesys_kronos.web")

DEFAULT_DATABASE = Path("data/web/village.db")
RECENT_EVENTS = 100
DEFAULT_INTERVAL_MS = 200
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")
# Gives waiting requests a turn at the lock when a tick takes longer than the interval.
MIN_PAUSE_SECONDS = 0.02
FAILED_RUN = "The simulation failed. It was paused and went back to its last save."

Publish = Callable[[str, dict[str, Any]], None]


class Village:
    """The simulation behind the server; every method may be called from any thread."""

    def __init__(self, database: Path = DEFAULT_DATABASE, seed: int = 7, reset: bool = False):
        self.publish: Publish = lambda name, payload: None
        self._lock = threading.RLock()  # the engine
        # Starting and stopping auto-run. Reentrant, because sending to a client that
        # stopped answering disconnects it on the spot, and that may pause the run.
        self._run_lock = threading.RLock()
        self._stop = threading.Event()
        self._stop.set()
        self._interval = DEFAULT_INTERVAL_MS / 1000
        self._run_id = secrets.token_hex(4)

        scenario = scenario_to_run(database, None, reset)
        config = ConfigBuilder().database(database).seed(seed).scenario(scenario).build()
        self._sim = Simulation.create(config, reset=reset)

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def state(self) -> dict[str, Any]:
        with self._lock:
            snapshot = self._sim.snapshot.build(recent_event_limit=RECENT_EVENTS)
            snapshot["run_id"] = self._run_id
            # A copy: the snapshot shares lists with the engine, which later ticks
            # change while the caller is still sending it.
            return json.loads(json.dumps(snapshot))

    def welcome(self, send: Publish) -> None:
        """Send a new client the current state, in order with what everyone gets."""
        with self._lock:
            with self._run_lock:
                send("auto_run", {"running": self.running})
            send("state_update", self.state())

    def tick(self) -> dict[str, Any]:
        """Advance one tick. If it fails, the village goes back to its last save."""
        with self._lock:
            try:
                self._sim.step()
            except Exception:
                self._sim.reopen()
                self._run_id = secrets.token_hex(4)
                self._publish_state()
                raise
            return self._publish_state()

    def reset(self, scenario: str) -> dict[str, Any]:
        """Start a new village. Raises ``ScenarioResolutionError`` and changes
        nothing if the scenario does not exist."""
        self.pause()
        with self._lock:
            self._sim.reset(scenario)
            self._run_id = secrets.token_hex(4)
            return self._publish_state()

    def run(self, interval_ms: int = DEFAULT_INTERVAL_MS) -> None:
        with self._run_lock:
            self._interval = min(max(interval_ms, 0), 60_000) / 1000
            if self.running:
                return
            self._stop = threading.Event()
            self.publish("auto_run", {"running": True})
            threading.Thread(target=self._auto_run, args=(self._stop,), daemon=True).start()

    def pause(self) -> None:
        # Not the engine's lock: pausing must not wait behind a queue of ticks.
        with self._run_lock:
            if self.running:
                self._stop.set()
                self.publish("auto_run", {"running": False})

    def close(self) -> None:
        self.pause()
        with self._lock:
            self._sim.close()

    def _publish_state(self) -> dict[str, Any]:
        # Published under the lock, so clients receive states in order.
        snapshot = self.state()
        self.publish("state_update", snapshot)
        return snapshot

    def _auto_run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            started = time.monotonic()
            try:
                with self._lock:
                    if stop.is_set():
                        return
                    self.tick()
            except Exception:
                logger.exception("The simulation failed during auto-run")
                self.pause()
                self.publish("server_error", {"message": FAILED_RUN})
                return
            elapsed = time.monotonic() - started
            stop.wait(max(MIN_PAUSE_SECONDS, self._interval - elapsed))


def _host_name(value: str) -> str | None:
    """The name in a Host header, without its port; None if it is malformed."""
    match = re.fullmatch(r"(\[[0-9a-f:.]+\]|[^:\[\]]+)(:\d*)?", value.strip().lower())
    return match[1].removesuffix(".") if match else None


class HostCheck:
    """Refuse requests addressed to another name, before Flask and Socket.IO see them.

    Without this, a site could point its own name at this computer (DNS
    rebinding). The browser would then take the village for a part of that site.
    """

    def __init__(self, app: Callable, allowed: Iterable[str]):
        self.app = app
        self.allowed = {_host_name(name) for name in allowed}

    def __call__(self, environ, start_response):
        host = environ.get("HTTP_HOST", "")
        if _host_name(host) in self.allowed:
            return self.app(environ, start_response)
        refusal = Response(
            "This server does not answer to that host name. "
            "Start it with --allowed-host NAME to allow one.\n",
            status=403,
            mimetype="text/plain",
        )
        return refusal(environ, start_response)


def create_app(village: Village, allowed_hosts: Iterable[str] = ()) -> tuple[Flask, SocketIO]:
    """The web application. It answers requests to this computer or ``allowed_hosts``."""
    app = Flask(__name__, static_folder="static", static_url_path="")
    # No cors_allowed_origins: Socket.IO then accepts this server's own pages only.
    socketio = SocketIO(app, async_mode="threading")
    app.wsgi_app = HostCheck(app.wsgi_app, (*LOCAL_HOSTS, *allowed_hosts))
    village.publish = socketio.emit
    clients: set[str] = set()
    clients_lock = threading.Lock()

    @app.before_request
    def refuse_other_sites():
        # A page on another site can send a POST here without asking first.
        origin = request.headers.get("Origin")
        if request.method == "POST" and origin and urlsplit(origin).netloc != request.host:
            return jsonify(error="cross-origin request refused"), 403

    @app.errorhandler(ScenarioResolutionError)
    def unknown_scenario(error):
        return jsonify(error=str(error), scenarios=list(SCENARIOS)), 400

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/scenarios")
    def scenarios():
        return jsonify(
            [
                {"key": s.key, "label": s.label, "description": s.description}
                for s in SCENARIOS.values()
            ]
        )

    @app.get("/api/state")
    def state():
        return jsonify(village.state())

    @app.post("/api/tick")
    def tick():
        return jsonify(village.tick())

    @app.post("/api/reset")
    def reset():
        return jsonify(village.reset(request.args.get("scenario", "baseline")))

    @socketio.on_error_default
    def socket_error(error):
        if isinstance(error, ScenarioResolutionError):
            message = str(error)
        else:
            logger.error("Socket event failed", exc_info=error)
            message = "The server could not do that. See its log for details."
        emit("server_error", {"message": message})

    @socketio.on("connect")
    def connect(auth=None):
        with clients_lock:
            clients.add(request.sid)
        village.welcome(emit)

    @socketio.on("disconnect")
    def disconnect(reason=None):
        with clients_lock:
            clients.discard(request.sid)
            nobody_left = not clients
        if nobody_left:
            village.pause()

    @socketio.on("tick")
    def socket_tick(data=None):
        village.tick()

    @socketio.on("reset")
    def socket_reset(data=None):
        scenario = data.get("scenario") if isinstance(data, dict) else None
        village.reset(str(scenario or "baseline"))

    @socketio.on("auto_tick")
    def socket_auto_tick(data=None):
        data = data if isinstance(data, dict) else {}
        if not data.get("enabled"):
            village.pause()
            return
        interval = data.get("interval")
        village.run(interval if isinstance(interval, int) else DEFAULT_INTERVAL_MS)

    return app, socketio


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve the village in a browser. Continues the saved village if there is one."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on. The default is reachable from this computer only; "
        "0.0.0.0 lets anyone on the network control the village, without a login",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="NAME",
        help="a name or address under which others open this server, such as "
        "192.168.1.20; may be given several times. localhost, 127.0.0.1, [::1] and "
        "the address given with --host always work",
    )
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE, help="village database")
    parser.add_argument("--reset", action="store_true", help="start a new village")
    parser.add_argument("--seed", type=int, default=7, help="seed for a new village")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Before the village is opened: another server may be using it.
    family = socket.AF_INET6 if ":" in args.host else socket.AF_INET
    try:
        socket.create_server((args.host, args.port), family=family).close()
    except OSError as error:
        sys.exit(f"Cannot listen on {args.host}:{args.port}: {error}")
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # no line per request
    # Lets `docker stop` and similar close the database properly.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))

    try:
        village = Village(args.db, seed=args.seed, reset=args.reset)
    except VillageInUse as error:
        sys.exit(f"Cannot start: {error}")
    own_host = f"[{args.host}]" if ":" in args.host else args.host
    app, socketio = create_app(village, [own_host, *args.allowed_host])
    print(f"Genesys Kronos: http://{args.host}:{args.port} (village: {args.db}, Ctrl+C to stop)")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("Warning: anyone who can reach this address can control the village.")
        if args.host in ("0.0.0.0", "::") and not args.allowed_host:
            print("Only this computer gets an answer until you add --allowed-host NAME.")
    try:
        socketio.run(app, host=args.host, port=args.port, allow_unsafe_werkzeug=True)
    finally:
        village.close()


if __name__ == "__main__":
    main()
