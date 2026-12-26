"""Stage the same pinned sources as qvr ci source for demos and timings."""
from pathlib import Path
import os
import subprocess
import argparse

from quivers.packages.ci import read_config, stage_sources

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--stage", type=Path)
parser.add_argument("members", nargs="*")
args = parser.parse_args()
stage = args.stage or Path(os.environ["RUNNER_TEMP"]) / "neural"
if stage.exists() and any(stage.iterdir()):
    parser.error("The staging directory must be empty")
stage = stage.resolve()
packages = stage_sources(root, read_config(root), stage)
for name in args.members:
    for command in (["lock"], ["fetch"], ["build", "--offline"]):
        subprocess.run(["qvr", *command, "--package", "."], cwd=packages[name], check=True)
if "GITHUB_ENV" in os.environ:
    with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
        print(f"QVR_LM_SOURCE={packages['lm']}", file=stream)
        print(f"QVR_NEURAL_SOURCE={packages['neural'].parents[1]}", file=stream)
else:
    print("Staged workspace", packages["neural"].parents[1])
    print("Staged lm", packages["lm"])
