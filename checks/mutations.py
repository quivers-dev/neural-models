"""Challenge the checked clients with explicit source changes in a staged checkout.

The member jobs establish the unmodified baseline on the same commit.
Timeouts, failures to collect tests and unrelated compiler errors must fail
the job, even though each mutation is expected to break a check.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from quivers.packages.ci import read_config, stage_sources


ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads(Path(__file__).with_name("mutations.json").read_text())


def checked(*command, cwd):
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True, timeout=1800)


def detect(case, source, roots):
    """Return the expectation or static check that distinguishes a mutant."""
    if case["tests"]:
        result = checked(
            "qvr", "test", "--no-cache", "--json", *roots, *case["tests"], cwd=source
        )
        if result.returncode:
            print(result.stdout, result.stderr)
            if result.returncode != 1:
                result.check_returncode()
            for module in json.loads(result.stdout)["modules"]:
                for test in module["results"]:
                    if test["status"] == "failed":
                        return test["name"]
                error = module.get("error", "")
                identifier = case["name"].split("-")[0]
                expected = {
                    "PM1": "[qiec-call] call to 'G.read' argument 0: expected G.Source, got F.Source",
                    "MS10": "static assertion failed: ordered_pair()",
                    "CX1": "static assertion failed: ordered_pair()",
                    "TH1": "violates the law 'unfold'",
                    "TH2": "violates the law 'expand'",
                }
                if identifier in expected and expected[identifier] in error:
                    return error
            raise RuntimeError("QVR failed without a distinguishing check")
    for path, match in case["pytests"]:
        project = (source / path).parents[1]
        if project.parent.name == "examples":
            for args in (["lock"], ["fetch"], ["build", "--offline"]):
                subprocess.run(["qvr", *args], cwd=project, check=True, timeout=1800)
        result = checked(
            sys.executable, "-m", "pytest", "-q", "-x", "--tb=short",
            *(["-k", match] if match else []), str(source / path), cwd=project
        )
        if result.returncode:
            print(result.stdout, result.stderr)
            if result.returncode == 1:
                failed = [s for s in result.stdout.splitlines() if s.startswith("FAILED ")]
                if failed and ("AssertionError" in result.stdout or "E   assert " in result.stdout):
                    return failed[0]
            raise RuntimeError("pytest failed without a distinguishing assertion")
    raise AssertionError(f"{case['name']} survived")


def run(groups):
    with tempfile.TemporaryDirectory(prefix="neural-mutants-") as directory:
        packages = stage_sources(ROOT, read_config(ROOT), Path(directory))
        source = packages["neural"].parents[1]
        roots = [
            part for path in packages.values()
            for part in ("--root", str(path / "src" if (path / "src").is_dir() else path))
        ]
        failures = []
        for case in CASES:
            if case["file"].split("/")[1] not in groups:
                continue
            path = source / case["file"]
            text = path.read_text()
            if text.count(case["old"]) != 1:
                raise ValueError(f"Stale mutation {case['name']}")
            print("Checking", case["name"], flush=True)
            try:
                path.write_text(text.replace(case["old"], case["new"]))
                print("Detected by", detect(case, source, roots), flush=True)
            except (AssertionError, RuntimeError, subprocess.SubprocessError) as exc:
                failures.append((case["name"], str(exc)))
                print("Failure", case["name"], exc, flush=True)
            finally:
                path.write_text(text)
        if failures:
            raise SystemExit(str(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=sorted({c["file"].split("/")[1] for c in CASES}))
    run(parser.parse_args().groups)
