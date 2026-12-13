"""Установить зависимости для текстовых ноутбуков или для всего проекта (fashion)."""

import argparse
from pathlib import Path
import subprocess
import sys
import tomllib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=("text", "fashion"), nargs="?", default="text")
args = parser.parse_args()
settings = Path(__file__).resolve().parents[1] / "pyproject.toml"
project = tomllib.loads(settings.read_text(encoding="utf-8"))["project"]
packages = project["dependencies"]
if args.task == "fashion":
    packages += project["optional-dependencies"]["fashion"]
subprocess.run([sys.executable, "-m", "pip", "install", *packages], check=True)
