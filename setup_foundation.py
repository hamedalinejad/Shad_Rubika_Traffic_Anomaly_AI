# Embedded Python may exclude the script directory and installed packages.
import sys, sysconfig
from pathlib import Path
for directory in (str(Path(__file__).resolve().parent), sysconfig.get_path("purelib")):
    if directory not in sys.path:
        sys.path.insert(0, directory)

"""Offline-only verification and smoke test."""
from offline import weights, WEIGHTS
from ai_engine.foundation import Family, REPOS, torch, CONTEXT

if __name__ == '__main__':
    weights(False)
    torch.set_num_threads(2)
    for family in REPOS:
        model = Family(family, WEIGHTS)
        with torch.no_grad():
            print(family, model.predict(torch.linspace(1, 2, CONTEXT)[None])[0,2].tolist())
