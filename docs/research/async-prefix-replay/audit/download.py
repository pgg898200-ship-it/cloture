"""Download and verify the 15 pinned NetEaseCrowd partitions."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

REVISION = "2c3d461d8cfac70623da86110282876f6555121c"
BASE = f"https://raw.githubusercontent.com/fuxiAIlab/NetEaseCrowd-Dataset/{REVISION}/data"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    hashes = json.loads(Path(__file__).with_name("sha256.json").read_text())
    for name, expected in hashes.items():
        path = args.directory / name
        if path.exists() and digest(path) == expected:
            print(f"Verified {name}", flush=True)
            continue
        with tempfile.NamedTemporaryFile(dir=args.directory, delete=False) as temp:
            pending = Path(temp.name)
        try:
            with urlopen(f"{BASE}/{name}", timeout=60) as response, pending.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if digest(pending) != expected:
                raise ValueError(f"Digest mismatch for {name}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        print(f"Verified {name}", flush=True)

if __name__ == "__main__":
    main()
