"""Run a Proposed experiment from the repository root."""
import argparse
import sys
from importlib import import_module

COMMANDS = {
    "train": "training.train",
    "resume": "training.resume",
    "eval": "evaluation.evaluate",
    "verify": "evaluation.verify",
    "calibrate": "evaluation.calibrate",
    "plot": "plot.learning",
    "export": "plot.export",
    "explain": "plot.explain",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    module = import_module("proposed." + COMMANDS[options.command])
    return module.main(options.args)


if __name__ == "__main__":
    sys.exit(main())
