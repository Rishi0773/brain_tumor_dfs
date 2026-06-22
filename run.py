import sys
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
UI = ROOT / 'ui'
for p in (str(ROOT), str(SRC), str(UI)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(ROOT)
if __name__ == '__main__':
    from tkinter_app import run_app
    run_app()