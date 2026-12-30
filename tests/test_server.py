"""The web server, driven over HTTP and Socket.IO with a real engine behind it."""

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from flask_socketio import SocketIO

from village_sim.simulation.scenarios import SCENARIOS
from village_sim.web.server import Village, create_app, main, parse_args

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def village(tmp_path):
    village = Village(tmp_path / "v.db", seed=3)
    yield village
    village.close()


@pytest.fixture
def server(village):
    return create_app(village)


@pytest.fixture
def http(server):
    return server[0].test_client()


def wait_until(condition, seconds=30):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def names(client):
    return [message["name"] for message in client.get_received()]


class TestSharedVillage:
    def test_parallel_requests_all_succeed_and_every_tick_counts(self, server, http):
        app, _ = server

        def tick(_):
            return app.test_client().post("/api/tick")

        with ThreadPoolExecutor(4) as pool:
            responses = list(pool.map(tick, range(24)))
        assert [r.status_code for r in responses] == [200] * 24
        assert sorted(r.json["tick"] for r in responses) == list(range(1, 25))
        assert http.get("/api/state").json["tick"] == 24

    def test_step_reset_and_read_during_auto_run(self, server, village):
        app, _ = server
        village.run(interval_ms=0)

        def request(n):
            client = app.test_client()
            if n % 5 == 4:
                return client.post("/api/reset")
            return client.get("/api/state") if n % 2 else client.post("/api/tick")

        with ThreadPoolExecutor(4) as pool:
            codes = [r.status_code for r in pool.map(request, range(20))]
        assert codes == [200] * 20

    def test_reset_closes_the_old_engine(self, village, http):
        old = village._sim._engine
        assert http.post("/api/reset?scenario=C").json["scenario_name"] == "C"
        with pytest.raises(Exception, match="closed"):
            old.memory_store.connection.execute("SELECT 1")

    def test_unknown_scenario_is_a_400_and_changes_nothing(self, http):
        http.post("/api/tick")
        before = http.get("/api/state").json
        response = http.post("/api/reset?scenario=atlantis")
        assert response.status_code == 400
        assert "atlantis" in response.json["error"]
        after = http.get("/api/state").json
        assert (after["tick"], after["run_id"]) == (before["tick"], before["run_id"])

    def test_reset_changes_the_run_id(self, http):
        before = http.get("/api/state").json["run_id"]
        assert http.post("/api/reset").json["run_id"] != before


    def test_a_state_does_not_change_after_it_was_taken(self, village):
        # Flask turns it into JSON after the lock is released, during later ticks.
        for _ in range(3):
            village.tick()
        state = village.state()
        before = json.dumps(state)
        for _ in range(3):
            village.tick()
        assert json.dumps(state) == before


class TestRestart:
    def test_village_continues_with_its_scenario(self, tmp_path):
        first = Village(tmp_path / "v.db")
        first.reset("C")
        for _ in range(3):
            first.tick()
        before = first.state()
        first.close()

        second = Village(tmp_path / "v.db")
        after = second.state()
        settings = second._sim.config
        second.close()
        assert after["tick"] == 3
        assert after["scenario_name"] == "C"
        assert settings.shortage_chance == SCENARIOS["C"].config_overrides["shortage_chance"]
        assert [a["position"] for a in after["agents"]] == [a["position"] for a in before["agents"]]

    def test_the_village_can_be_reset_between_two_saves(self, http):
        """The old village holds the database until it is closed."""
        assert http.post("/api/tick").get_json()["tick"] == 1
        response = http.post("/api/reset")
        assert response.status_code == 200
        assert response.get_json()["tick"] == 0
        assert http.post("/api/tick").get_json()["tick"] == 1

    def test_reset_option_starts_over(self, tmp_path):
        first = Village(tmp_path / "v.db")
        first.tick()
        first.close()
        second = Village(tmp_path / "v.db", reset=True)
        assert second.state()["tick"] == 0
        second.close()


class TestFailedTick:
    def test_the_village_goes_back_to_its_last_save(self, server, village, monkeypatch):
        """It used to go on with people who were half updated, and to save them."""
        app, socketio = server
        http, client = app.test_client(), socketio.test_client(app)
        states = {}
        for _ in range(27):
            state = http.post("/api/tick").json
            states[state["tick"]] = state["agents"]
        run_id = state["run_id"]
        client.get_received()
        handler = type(village._sim._engine.action_handler)
        execute, calls = handler.execute, []

        def broken(*args):
            calls.append(args)
            if len(calls) == 2:  # one villager has acted, the others have not
                raise RuntimeError("engine bug")
            return execute(*args)

        monkeypatch.setattr(handler, "execute", broken)
        app.config["PROPAGATE_EXCEPTIONS"] = False
        assert http.post("/api/tick").status_code == 500
        (sent,) = [m["args"][0] for m in client.get_received() if m["name"] == "state_update"]
        assert sent["tick"] == 25  # the page shows it at once, with a new log and new charts
        assert sent["run_id"] != run_id
        for tick in (26, 27):
            state = http.post("/api/tick").json
            assert (state["tick"], state["agents"]) == (tick, states[tick])


class TestAutoRun:
    def test_runs_until_paused_and_tells_every_client(self, server, village):
        app, socketio = server
        one, two = socketio.test_client(app), socketio.test_client(app)
        two.get_received()
        one.emit("auto_tick", {"enabled": True, "interval": 0})
        wait_until(lambda: village.state()["tick"] >= 2)
        one.emit("auto_tick", {"enabled": False})
        stopped = village.state()["tick"]
        time.sleep(0.3)
        assert village.state()["tick"] == stopped
        received = two.get_received()
        assert [m["args"][0]["running"] for m in received if m["name"] == "auto_run"] == [
            True,
            False,
        ]
        ticks = [m["args"][0]["tick"] for m in received if m["name"] == "state_update"]
        assert ticks == list(range(1, stopped + 1))

    def test_stops_when_the_last_client_leaves(self, server, village):
        app, socketio = server
        one, two = socketio.test_client(app), socketio.test_client(app)
        one.emit("auto_tick", {"enabled": True, "interval": 0})
        one.disconnect()
        assert village.running
        two.disconnect()
        assert not village.running

    def test_a_failing_tick_stops_the_run_and_is_reported(self, server, village, monkeypatch):
        app, socketio = server
        client = socketio.test_client(app)
        client.get_received()

        def broken():
            raise RuntimeError("engine bug")

        monkeypatch.setattr(village._sim, "step", broken)
        client.emit("auto_tick", {"enabled": True, "interval": 0})
        wait_until(lambda: not village.running)
        wait_until(lambda: "server_error" in names(client))

    def test_a_client_that_joins_during_a_run_gets_the_states_in_order(
        self, server, village, monkeypatch
    ):
        app, socketio = server
        read, others = village.state, []

        def tick_arrives_meanwhile():
            state = read()
            if not others:
                others.append(threading.Thread(target=village.tick))
                others[0].start()
                others[0].join(timeout=1)
            return state

        monkeypatch.setattr(village, "state", tick_arrives_meanwhile)
        client = socketio.test_client(app)
        others[0].join()
        states = [m["args"][0] for m in client.get_received() if m["name"] == "state_update"]
        assert [state["tick"] for state in states] == [0, 1]

    def test_pausing_while_a_run_starts_is_reported_last(self, village):
        published, others = [], []

        def publish(name, payload):
            if name == "auto_run" and payload["running"]:
                others.append(threading.Thread(target=village.pause))
                others[0].start()
                others[0].join(timeout=1)
            if name == "auto_run":
                published.append(payload["running"])

        village.publish = publish
        village.run()
        others[0].join()
        assert not village.running
        assert published == [True, False]

    def test_the_last_client_can_be_found_gone_while_a_run_starts(self, server, village):
        # Sending to a client that stopped answering disconnects it on the spot,
        # which pauses the run from inside `run`.
        app, socketio = server
        client = socketio.test_client(app)
        send, gone = village.publish, []

        def publish(name, payload):
            if not gone:
                gone.append(client)
                client.disconnect()
            send(name, payload)

        village.publish = publish
        starter = threading.Thread(target=village.run, daemon=True)
        starter.start()
        starter.join(timeout=20)
        assert not starter.is_alive(), "deadlock"
        assert not village.running

    def test_starting_twice_runs_one_loop(self, village):
        before = threading.active_count()
        village.run()
        village.run()
        assert threading.active_count() == before + 1

    def test_unknown_scenario_over_the_socket_is_reported(self, server):
        app, socketio = server
        client = socketio.test_client(app)
        client.get_received()
        client.emit("reset", {"scenario": "atlantis"})
        assert names(client) == ["server_error"]


class TestOtherSites:
    HANDSHAKE = "/socket.io/?EIO=4&transport=polling"

    def test_socket_handshake(self, http):
        own = http.get(self.HANDSHAKE, headers={"Origin": "http://localhost"})
        other = http.get(self.HANDSHAKE, headers={"Origin": "https://evil.example"})
        assert own.status_code == 200
        assert other.status_code == 400
        assert "Access-Control-Allow-Origin" not in other.headers

    def test_post(self, http):
        other = http.post("/api/tick", headers={"Origin": "https://evil.example"})
        own = http.post("/api/tick", headers={"Origin": "http://localhost"})
        assert (other.status_code, own.status_code) == (403, 200)
        assert http.get("/api/state").json["tick"] == 1


class TestHostNames:
    """A site may point its own name at this computer (DNS rebinding)."""

    PATHS = ("/", "/api/state", "/socket.io/?EIO=4&transport=polling")

    @pytest.mark.parametrize("host", ["localhost", "127.0.0.1:5000", "[::1]:5000", "LOCALHOST.:80"])
    def test_this_computer_is_answered(self, http, host):
        # Docker publishes the port here, so these are its names too.
        assert [http.get(p, headers={"Host": host}).status_code for p in self.PATHS] == [200] * 3

    @pytest.mark.parametrize(
        "host",
        ["evil.example", "evil.example:5000", "localhost.evil.example", "127.0.0.1.evil.example",
         "[::1].evil.example", "0.0.0.0", "localhost@evil.example", ""],
    )
    def test_other_names_are_refused(self, http, host):
        same_site = {"Host": host, "Origin": f"http://{host}"}
        assert [http.get(p, headers=same_site).status_code for p in self.PATHS] == [403] * 3
        assert http.post("/api/tick", headers=same_site).status_code == 403
        assert http.get("/api/state").json["tick"] == 0

    def test_further_names_can_be_allowed(self, village):
        app, _ = create_app(village, parse_args(["--allowed-host", "village.lan"]).allowed_host)
        http = app.test_client()
        origin = {"Host": "village.lan:5000", "Origin": "http://village.lan:5000"}
        assert http.post("/api/tick", headers=origin).status_code == 200
        assert http.get("/", headers={"Host": "other.lan"}).status_code == 403


class TestStartUp:
    def test_listens_on_this_computer_only_unless_asked(self):
        assert parse_args([]).host == "127.0.0.1"
        assert parse_args(["--host", "0.0.0.0"]).host == "0.0.0.0"

    def test_a_busy_port_is_reported_before_the_village_is_touched(self, tmp_path):
        saved = Village(tmp_path / "v.db")
        saved.tick()
        saved.close()
        with socket.create_server(("127.0.0.1", 0)) as other:
            port = other.getsockname()[1]
            with pytest.raises(SystemExit, match=str(port)):
                main(["--port", str(port), "--db", str(tmp_path / "v.db"), "--reset"])
        after = Village(tmp_path / "v.db")
        assert after.state()["tick"] == 1
        after.close()

    def test_a_village_that_is_open_elsewhere_is_reported(self, tmp_path, monkeypatch):
        monkeypatch.setattr(SocketIO, "run", lambda *args, **kwargs: pytest.fail("it started"))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        village = Village(tmp_path / "v.db")
        with pytest.raises(SystemExit, match="v.db is already open"):
            main(["--port", str(port), "--db", str(tmp_path / "v.db")])
        village.close()

    def test_server_script_serves_the_page_and_saves_on_sigterm(self, tmp_path):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        command = [sys.executable, str(ROOT / "server.py"), "--port", str(port)]
        process = subprocess.Popen(command, cwd=tmp_path, stdout=subprocess.DEVNULL)

        def ready():
            assert process.poll() is None, "server exited"
            try:
                return urllib.request.urlopen(base, timeout=5).status == 200
            except OSError:
                return False

        try:
            wait_until(ready, seconds=90)
            post = urllib.request.Request(f"{base}/api/tick", method="POST")
            assert urllib.request.urlopen(post, timeout=60).status == 200
        finally:
            process.terminate()
        assert process.wait(timeout=30) == 0
        village = Village(tmp_path / "data/web/village.db")
        assert village.state()["tick"] == 1
        village.close()
