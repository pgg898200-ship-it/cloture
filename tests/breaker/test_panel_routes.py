"""Keep the fixed-panel research claims reproducible in the existing breaker job."""
import json
from pathlib import Path
import subprocess
import sys


STUDY = Path(__file__).resolve().parents[2] / "research" / "panel-routes"


def test_exhaustive_panel_bounds_and_repairs():
    subprocess.run(
        [sys.executable, "-m", "unittest", "-q", "test_panelcert", "test_topology"],
        cwd=STUDY, check=True,
    )


def test_recorded_routes_and_replay_results():
    replay = subprocess.check_output([sys.executable, "replay.py"], cwd=STUDY)
    assert json.loads(replay) == json.loads((STUDY / "replay_results.json").read_bytes())
