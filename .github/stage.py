"""Stage the same pinned sources as qvr ci source for demos and timings."""
from pathlib import Path
import os
import subprocess
import sys

from quivers.packages.ci import read_config, stage_sources

root = Path(__file__).resolve().parents[1]
stage = Path(os.environ["RUNNER_TEMP"]) / "neural"
packages = stage_sources(root, read_config(root), stage)
for name in sys.argv[1:]:
    for args in (["lock"], ["fetch"], ["build", "--offline"]):
        subprocess.run(["qvr", *args, "--package", "."], cwd=packages[name], check=True)
with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
    print(f"QVR_LM_SOURCE={packages['lm']}", file=stream)
    print(f"QVR_NEURAL_SOURCE={packages['neural'].parents[1]}", file=stream)
