"""Compare the packaged browser implementation with the PyTorch training path."""

import importlib.util
import json
from pathlib import Path
import subprocess

import torch

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("decoder", HERE / "train.py")
decoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decoder)


def test_generation():
    subprocess.run(["node", "tests/test_model.mjs"], cwd=HERE, check=True)


def test_browser_matches_training():
    # Compare all 64 logits, including tokens later excluded by the grammar.
    program = """
      import {readFileSync} from "node:fs";
      import {step} from "./model.js";
      const weights = JSON.parse(readFileSync("weights.json"));
      const inputs = JSON.parse(readFileSync(0));
      console.log(JSON.stringify(inputs.map(input => step(weights, input).passes)));
    """
    params = json.loads((HERE / "weights.json").read_text())
    model = decoder.Decoder().double()
    model.load_state_dict(
        {k: torch.tensor(params[k], dtype=torch.float64) for k in model.state_dict()}
    )
    examples = decoder.examples(params["counts"])
    inputs = [
        dict(history=h, relation=k, conditioned=active, allowed=[0, 1, 2], passes=2)
        for h, k, active, _, _ in examples
    ]
    raw = subprocess.check_output(
        ["node", "--input-type=module", "-e", program],
        input=json.dumps(inputs),
        text=True,
        cwd=HERE,
    )
    browser = json.loads(raw)
    for depth in (1, 2):
        expected = model(
            torch.tensor([row["history"] for row in inputs]),
            torch.tensor([row["relation"] for row in inputs]),
            torch.tensor([row["conditioned"] for row in inputs]),
            passes=depth,
        )
        actual = torch.tensor(
            [passes[depth - 1]["logits"] for passes in browser], dtype=torch.float64
        )
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
