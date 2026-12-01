#!/usr/bin/env python3
"""Run the dependency-free CPU suites from any working directory."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUITES = [
    ['discover', '-s', 'tests', '-p', '*_test.py'],
    ['test_memory'],
    ['discover', '-s', 'evaluation', '-p', 'test_*.py'],
    ['discover', '-s', 'astra_trial', '-p', 'test_*.py'],
    ['discover', '-s', 'extensions/kernelblaster_prior', '-p', 'test_*.py'],
]

def main():
    for suite in SUITES:
        result = subprocess.run([sys.executable, '-m', 'unittest', *suite], cwd=ROOT)
        if result.returncode:
            return result.returncode
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
