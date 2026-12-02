"""Sanity checks, experiments, figures. Stops at the first failure."""
import subprocess
import sys
import time
from pathlib import Path

start = time.time()
for script, *args in [["sanity.py"], ["run_experiments.py"], ["run_symmetry.py"],
                      ["run_ising2d.py", "3", "20"], ["run_ising2d.py", "4", "8"],   # ~48 min
                      ["ground_split_check.py"], ["make_figures.py"]]:
    subprocess.run([sys.executable, str(Path(__file__).parent / script), *args], check=True)
    print(f"--- {script} done at {(time.time() - start) / 60:.1f} min", flush=True)
