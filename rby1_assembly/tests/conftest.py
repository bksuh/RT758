"""Allow tests to locate the course simulator via RT758 when runtime/course is external."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sim_dir = Path(os.environ.get('RT758', str(ROOT / 'runtime/course'))) / 'sim'
for p in (ROOT / 'final', sim_dir):
    s = str(p)
    if p.exists() and s not in sys.path:
        sys.path.insert(0, s)
