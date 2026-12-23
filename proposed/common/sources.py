"""Source manifests shared by training, recovery and baseline evaluation."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_hashes():
    """Track executable modules, including nested packages, independently of cwd."""
    folders = ("common", "config", "environment", "evaluation", "models", "plot", "run", "training")
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in folders
        for path in sorted((ROOT / folder).rglob("*.py"))
    }


def fingerprint(mapping):
    encoded = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def matches_layout(group, saved, current):
    """Accept a recorded migration only when both complete manifests match."""
    registry = json.loads((ROOT / "common/layout.json").read_text())[group]
    return (fingerprint(saved) in registry["previous"]
            and fingerprint(current) == registry["current"])
