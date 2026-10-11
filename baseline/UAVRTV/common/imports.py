"""Register the unchanged shared environment without loading an RL model."""
from pathlib import Path
import sys

PROPOSED = Path(__file__).resolve().parents[3] / "proposed"
if str(PROPOSED) not in sys.path:
    sys.path.insert(0, str(PROPOSED))
