"""Copy the self-contained offline website into a new, static-only directory."""
import argparse
import shutil
from pathlib import Path

from backend.model import ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    shutil.copytree(ROOT / "frontend", args.output)
    shutil.copytree(ROOT / "results", args.output / "results")
