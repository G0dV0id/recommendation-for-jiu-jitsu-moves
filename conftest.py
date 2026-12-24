"""
Pytest auto-discovers this file and runs it before collecting tests.
This adds src/ to sys.path so test files can do `from similarity import ...`
without needing package installs or relative import gymnastics.
"""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))