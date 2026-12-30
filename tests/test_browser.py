"""The web page in a real browser.

Needs node and Playwright (``npm install playwright && npx playwright install
chromium``). Set PLAYWRIGHT_ROOT to the folder whose node_modules holds it, or
install it globally.
"""

import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from village_sim.web.server import Village, create_app

SCRIPT = Path(__file__).with_name("browser_smoke.mjs")


def _playwright_root():
    if not shutil.which("node"):
        return None
    candidates = [os.environ.get("PLAYWRIGHT_ROOT")]
    if shutil.which("npm"):
        found = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True)
        candidates.append(str(Path(found.stdout.strip()).parent))
    for root in filter(None, candidates):
        if (Path(root) / "node_modules" / "playwright").is_dir():
            return root
    return None


@pytest.mark.slow
def test_page_works_in_a_browser(tmp_path):
    root = _playwright_root()
    if root is None:
        pytest.skip("node with Playwright is not installed")
    village = Village(tmp_path / "v.db")
    app, _ = create_app(village)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = subprocess.run(
            ["node", str(SCRIPT), f"http://127.0.0.1:{server.server_port}"]
            + ([os.environ["SCREENSHOTS"]] if os.environ.get("SCREENSHOTS") else []),
            env={**os.environ, "PLAYWRIGHT_ROOT": root},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        village.close()
