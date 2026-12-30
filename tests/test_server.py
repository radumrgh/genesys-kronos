"""The web server, driven over HTTP and Socket.IO with a real engine behind it."""

import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from village_sim.simulation.scenarios import SCENARIOS
from village_sim.web.server import Village, create_app, parse_args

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

    def test_reset_option_starts_over(self, tmp_path):
        first = Village(tmp_path / "v.db")
        first.tick()
        first.close()
        second = Village(tmp_path / "v.db", reset=True)
        assert second.state()["tick"] == 0
        second.close()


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


class TestStartUp:
    def test_listens_on_this_computer_only_unless_asked(self):
        assert parse_args([]).host == "127.0.0.1"
        assert parse_args(["--host", "0.0.0.0"]).host == "0.0.0.0"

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
