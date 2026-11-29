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


def test_expanded_article_matches_recorded_votes():
    from html.parser import HTMLParser

    class VoteData(HTMLParser):
        def __init__(self):
            super().__init__()
            self.inside = False
            self.payload = []

        def handle_starttag(self, tag, attrs):
            self.inside = tag == "script" and dict(attrs).get("id") == "studydata"

        def handle_endtag(self, tag):
            if tag == "script":
                self.inside = False

        def handle_data(self, data):
            if self.inside:
                self.payload.append(data)

    expanded = STUDY / "expanded"
    parser = VoteData()
    parser.feed((expanded / "article/index.html").read_text(encoding="utf-8"))
    payload = json.loads("".join(parser.payload))
    certified = disagreed = 0
    for language, items in payload["items"].items():
        flags = []
        for _, _, key, ballot in items:
            unanimous = len(set(ballot)) == 1 and ballot[0] != "?"
            flags.append(("1" if ballot[0] == key else "2") if unanimous else "0")
        assert "".join(flags) == payload["coverage"][language]["0010111022"]
        certified += len(items) - flags.count("0")
        disagreed += flags.count("2")
    assert (certified, disagreed) == (4137, 172)
    if all((expanded / folder / "votes.json.gz").exists() for folder in ("multilingual", "archive")):
        subprocess.run([sys.executable, "verify.py"], cwd=expanded, check=True)
