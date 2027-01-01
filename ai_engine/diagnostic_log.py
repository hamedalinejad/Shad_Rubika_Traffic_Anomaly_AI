"""Compact, formula-aware diagnostics for Shad/Rubika AI (loader)."""
from pathlib import Path
_a = Path(__file__).with_name("_diagnostic_log_a.py").read_text(encoding="utf-8")
_b = Path(__file__).with_name("_diagnostic_log_b.py").read_text(encoding="utf-8")
exec(compile(_a + _b, str(Path(__file__).resolve()), "exec"), globals())
