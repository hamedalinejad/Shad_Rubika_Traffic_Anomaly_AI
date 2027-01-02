from __future__ import annotations

# Embedded Python may omit the project root and portable site-packages.
import sys
import sysconfig
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
for directory in (str(PROJECT_ROOT), sysconfig.get_path("purelib")):
    if directory and directory not in sys.path:
        sys.path.insert(0, directory)

from ai_engine.dual_train import main


if __name__ == "__main__":
    main()
