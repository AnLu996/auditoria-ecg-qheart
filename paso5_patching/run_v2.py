"""Launcher para ejecutar 02_patch_v2.py desde cualquier contexto."""
import runpy, sys
from pathlib import Path
sys.argv = [__file__]
runpy.run_path(
    str(Path(__file__).resolve().parent / "scripts" / "02_patch_v2.py"),
    run_name="__main__"
)
