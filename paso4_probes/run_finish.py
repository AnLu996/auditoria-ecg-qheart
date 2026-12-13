import runpy, sys
from pathlib import Path
sys.argv = [__file__]
runpy.run_path(
    str(Path(__file__).resolve().parent / "scripts" / "03b_probe_finish.py"),
    run_name="__main__"
)
