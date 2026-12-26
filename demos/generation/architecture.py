"""Check candidate programs and infer a distribution over their depths.

Run execution.py first. Only the distribution over the three complete
programs in this experiment is updated. Parameter tensors remain frozen.
"""

from pathlib import Path
import hashlib
import json

from quivers.dsl import loads
from quivers.structural.patterns import from_term
from quivers.structural.signature import Term
from quivers.structural.theories.judgments import JudgmentFailure
import torch

import native

HERE = Path(__file__).resolve().parent


TYPING = "transformers.typing:"


def term(operation, *children):
    return Term(op=TYPING + operation, args=children)


def check():
    model = HERE / "learned/model.json"
    records = json.loads((HERE / "execution.json").read_text())
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if records["model_sha256"] != digest:
        raise ValueError("Rebuild the execution trace from this checkpoint")
    module = loads((HERE / "architecture.qvr").read_text(), roots=native.roots())
    status = module.theory_layer.views["parameterizations.models:tie"].obligations[0].status
    assert status == "established"
    # Only a pair spans the start symbol. One layer has no complete proof.
    def parse(tokens):
        return int(module.run("passes", data={"sentence": tokens}).value)

    depth = parse(("B", "B"))
    assert depth == 2
    assert parse(("B",)) == 0
    typing = TYPING + "TypeOf"
    judgment = module.judgments[typing]
    block, head = term("Block"), term("Readout")
    pair = term("Twice", block)
    schedules = [
        ("Then(Block, Readout)", term("Then", block, head), 1),
        ("Then(Twice(Block), Readout)", term("Then", pair, head), depth),
        (
            "Then(Twice(Twice(Block)), Readout)",
            term("Then", term("Twice", pair), head),
            depth * depth,
        ),
        ("Twice(Readout)", term("Twice", head), None),
        ("Then(Readout, Block)", term("Then", head, block), None),
        ("Twice(Block)", pair, None),
    ]
    programs = []
    logits = []
    for name, tree, passes in schedules:
        try:
            result = judgment.infer(
                typing, from_term(tree), from_term(term("Hidden")), None
            )[0][0].op.removeprefix(TYPING)
        except JudgmentFailure:
            result = None
        assert (result == "Scores") == (passes is not None)
        programs.append(dict(term=name, result=result, passes=passes))
        if passes is not None:
            step = next(
                row for row in records["depth"]["steps"] if row["passes"] == passes
            )
            logits.append(step["prediction"]["logits"])
    assert programs[-1]["result"] == "Hidden"
    matrix = torch.tensor(logits, dtype=torch.float64)
    priors = []
    for probabilities in ([1 / 3] * 3, [4 / 7, 2 / 7, 1 / 7]):
        prior = torch.tensor(probabilities, dtype=matrix.dtype)
        rows = []
        for observation in range(2):
            posterior = module.run("posterior", matrix, prior, observation).value
            joint = prior * matrix.softmax(1)[:, observation]
            torch.testing.assert_close(
                posterior, joint / joint.sum(), rtol=1e-10, atol=1e-12
            )
            rows.append(posterior.tolist())
        priors.append(dict(prior=probabilities, posterior=rows))
    return dict(
        programs=programs,
        obligation=status,
        depth=depth,
        priors=priors,
        model_sha256=digest,
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
