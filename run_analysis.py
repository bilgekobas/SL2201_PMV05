"""Run the current manuscript workflow from any working directory."""
from pathlib import Path
import subprocess
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys

ROOT = Path(__file__).resolve().parent
steps = """analysis paper session_tables checks pmv_bands check_bands half_hour half_verify half_plots
paired_subgroups sex_models check_sex figure6 sex_period table5 check_table5
eda_serial verify_eda overview""".split()

if __name__ == "__main__":
    for name in steps:
        print("Running", name, flush=True)
        options = ["--repository-votes"] if name == "analysis" and "--repository-votes" in sys.argv else []
        subprocess.run([sys.executable, str(ROOT / "analysis" / (name + ".py")), *options],
                       cwd=ROOT, check=True)
